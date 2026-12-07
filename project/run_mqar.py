# taken/modified from project/train_iwslt.py and project/eval_iwslt.py

import argparse
import csv
import json
import math
import os
import pickle
import random
import time

import numpy as np
import tqdm

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps
from minitorch.kv_cache import inference_mode
from project.benchmark import ATTENTION_BUILDERS, _parse_attn_kwargs, attention_params, build_model, count_params, env_info, with_position_flag
from project.run_machine_translation import loss_fn

# token id ranges: keys, then values, then filler tokens
n_keys = 256
n_values = 256
n_filler = 256
value0 = n_keys
filler0 = n_keys + n_values
vocab = n_keys + n_values + n_filler

# training curriculum and eval settings
phase1_len = 32
phase1_batch = 256
phase1_pairs = (2, 8)
phase2_lengths = [64, 128, 256, 512, 1024, 2048]
tokens_per_step = 8192
max_pairs = 128

val_len = 32
val_pairs = 8
val_seqs = 64
eval_pairs_for_length = 32
distance_bins = 8


# ---------------------------------------------------------------------------
# data & setup
# ---------------------------------------------------------------------------


def make_batch(rng, batch_size, seq_len, n_pairs, backend):
    inputs = rng.integers(filler0, vocab, size=(batch_size, seq_len))
    targets = np.zeros((batch_size, seq_len), dtype=np.int64)
    mask = np.zeros((batch_size, seq_len), dtype=bool)
    distance = np.zeros((batch_size, seq_len), dtype=np.int64)

    for b in range(batch_size):
        # sample distinct keys and random values, then place them at the front
        keys = rng.choice(n_keys, size=n_pairs, replace=False)
        vals = value0 + rng.integers(0, n_values, size=n_pairs)
        inputs[b, 0:2 * n_pairs:2] = keys
        inputs[b, 1:2 * n_pairs:2] = vals

        # put each key back into the sequence at a random query position after the prefix
        query_pos = rng.choice(np.arange(2 * n_pairs, seq_len), size=n_pairs, replace=False)
        for j in range(n_pairs):
            pos = query_pos[j]
            val_pos = 2 * j + 1
            inputs[b, pos] = keys[j]
            targets[b, pos] = vals[j]
            mask[b, pos] = True
            distance[b, pos] = pos - val_pos

    input_ids = minitorch.tensor_from_numpy(inputs.astype(np.float32), backend=backend)
    labels = minitorch.tensor_from_numpy(targets.astype(np.float32), backend=backend)
    label_token_weights = minitorch.tensor_from_numpy(mask.astype(np.float32), backend=backend)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "label_token_weights": label_token_weights,
        "inputs": inputs,
        "targets": targets,
        "mask": mask,
        "distance": distance,
    }


# taken/modified from train_iwslt.py
def default_run_name(args):
    parts = [args.attn]
    for kv in args.attn_arg or []:
        parts.append(kv.replace("=", "").replace(",", "-"))
    # include lr in the name so --resume doesn't pick up a run with a different lr
    parts.append(f"lr{args.lr:g}")
    parts.append(f"seed{args.seed}")
    if args.fused:
        parts.append("fused")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------


# taken/modified from save_checkpoint in train_iwslt.py
def save_checkpoint(run_dir, model, optimizer, state):
    arrays = {}
    for name, p in model.named_parameters():
        arrays[f"param/{name}"] = p.value.to_numpy()
        st = optimizer._states.get(id(p), {})
        if st:
            arrays[f"adam_m/{name}"] = np.asarray(st["exp_avg"])
            arrays[f"adam_v/{name}"] = np.asarray(st["exp_avg_sq"])
            arrays[f"adam_t/{name}"] = np.array(st["step"])
    tmp = os.path.join(run_dir, "ckpt_tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(run_dir, "ckpt.npz"))  # atomic-ish: no half-written ckpt
    with open(os.path.join(run_dir, "ckpt_meta.pkl"), "wb") as f:
        pickle.dump({**state, "py_rng": random.getstate(), "np_rng": np.random.get_state()}, f)


# taken/modified from load_checkpoint in train_iwslt.py
def load_checkpoint(run_dir, model, optimizer, backend):
    data = np.load(os.path.join(run_dir, "ckpt.npz"))
    for name, p in model.named_parameters():
        p.update(minitorch.tensor_from_numpy(data[f"param/{name}"], backend=backend))
        if f"adam_m/{name}" in data:
            optimizer._states[id(p)] = {
                "step": int(data[f"adam_t/{name}"]),
                "exp_avg": data[f"adam_m/{name}"].astype(np.float32),
                "exp_avg_sq": data[f"adam_v/{name}"].astype(np.float32),
            }
    with open(os.path.join(run_dir, "ckpt_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    random.setstate(meta["py_rng"])
    np.random.set_state(meta["np_rng"])
    return meta


# ---------------------------------------------------------------------------
# train / eval
# ---------------------------------------------------------------------------


# taken/modified from train_epoch in train_iwslt.py
def train_steps(model, optimizer, rng, state, args, backend, desc):
    model.train()
    n_steps = args.val_every
    if state["phase"] == 2:
        n_steps = min(n_steps, args.phase2_steps - state["phase2_step"])

    losses = []
    n_tokens = 0
    t_start = time.perf_counter()
    bar = tqdm.trange(n_steps, desc=desc, mininterval=5)
    for i in bar:
        state["step"] += 1
        if state["phase"] == 1:
            seq_len = phase1_len
            batch_size = phase1_batch
            n_pairs = int(rng.integers(phase1_pairs[0], phase1_pairs[1] + 1))
            optimizer.lr = args.lr * min(1.0, state["step"] / args.warmup)
        else:
            state["phase2_step"] += 1
            len_idx = (state["phase2_step"] - 1) % len(phase2_lengths)
            seq_len = phase2_lengths[len_idx]
            batch_size = tokens_per_step // seq_len
            hi_pairs = min(max_pairs, seq_len // 4)
            n_pairs = int(rng.integers(4, hi_pairs + 1))
            progress = state["phase2_step"] / args.phase2_steps
            optimizer.lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

        batch = make_batch(rng, batch_size, seq_len, n_pairs, backend)
        optimizer.zero_grad()
        loss = loss_fn(batch=batch, model=model)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        del loss  # free grad graph before the next step so long seqs don't OOM
        n_tokens += batch_size * seq_len
        bar.set_postfix(loss=f"{losses[-1]:.3f}")
    elapsed = time.perf_counter() - t_start
    state["train_s"] += elapsed
    return float(np.mean(losses)), elapsed, n_tokens / elapsed


# taken/modified from greedy_translate in train_iwslt.py
def predict(model, inputs, backend, chunk=1024):
    batch_size, seq_len = inputs.shape
    cache = model.init_cache(batch_size, seq_len)
    preds = []
    for start in range(0, seq_len, chunk):
        ids = np.array(inputs[:, start:start + chunk], dtype=np.float32)
        logits = model.step(minitorch.tensor_from_numpy(ids, backend=backend), cache)
        preds.append(logits.to_numpy().argmax(axis=-1))
    return np.concatenate(preds, axis=1)


# taken/modified from eval_loss in train_iwslt.py
def eval_recall(model, seq_len, n_pairs, n_seqs, seed, backend):
    rng = np.random.default_rng(seed)
    batch_size = max(1, min(n_seqs, tokens_per_step // seq_len))
    hits = []
    distances = []
    t0 = time.perf_counter()
    n_batches = math.ceil(n_seqs / batch_size)
    with inference_mode(model):
        for _ in range(n_batches):
            batch = make_batch(rng, batch_size, seq_len, n_pairs, backend)
            preds = predict(model, batch["inputs"], backend)
            mask = batch["mask"]
            hits.append(preds[mask] == batch["targets"][mask])
            distances.append(batch["distance"][mask])
    elapsed = time.perf_counter() - t0
    return np.concatenate(hits), np.concatenate(distances), elapsed


# taken/modified from bootstrap_bleu in eval_iwslt.py
def bootstrap_recall(hits, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n, scores = len(hits), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(hits[idx].mean())
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


# taken/modified from train_iwslt.py
def cache_floats_per_token_per_layer(model, backend):
    with inference_mode(model):
        cache = model.init_cache(1, 2)
        model.step(minitorch.tensor_from_numpy(np.zeros((1, 1), dtype=np.float32), backend=backend), cache)
    n_layers = len(model.transformer_layers())
    return cache.bytes_per_token() // 4 // n_layers


# taken/modified from main in train_iwslt.py
def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def done_keys(path, key):
    if not os.path.exists(path):
        return set()
    seen = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            seen.add(int(r[key]))
    return seen


# ---------------------------------------------------------------------------
# cli / main
# ---------------------------------------------------------------------------


# taken/modified from parse_args in train_iwslt.py
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attn", default="mha", choices=sorted(ATTENTION_BUILDERS))
    p.add_argument("--attn-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=50, help="phase-1 steps of linear learning-rate warmup")
    p.add_argument("--seed", type=int, default=11111)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--target", type=float, default=0.95, help="phase 1 ends at this validation recall")
    p.add_argument("--phase1-steps", type=int, default=2000, help="phase 1 ends here at the latest")
    p.add_argument("--phase2-steps", type=int, default=300)
    p.add_argument("--val-every", type=int, default=50, help="steps between validation + checkpoint")
    p.add_argument("--eval-lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    p.add_argument("--eval-pairs", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--pairs-length", type=int, default=2048, help="context length of the pairs sweep")
    p.add_argument("--eval-seqs", type=int, default=32, help="sequences per evaluation point")
    p.add_argument("--runs-dir", default="runs/mqar")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()
    args.attn_arg = with_position_flag(args.attn, args.attn_arg)
    return args


# taken/modified from main in train_iwslt.py
def main():
    args = parse_args()
    run_name = args.run_name or default_run_name(args)
    run_dir = os.path.join(args.runs_dir, run_name)
    if os.path.exists(os.path.join(run_dir, "metrics.csv")) and not args.resume:
        raise SystemExit(f"{run_dir} already has results; use --resume or a new --run-name")
    os.makedirs(run_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    backend = minitorch.TensorBackend(CudaKernelOps)

    np.random.seed(args.seed)  # same init for every run of a given variant
    model = build_model(args.attn, vocab, args.n_embd, args.n_head, n_positions=max(args.eval_lengths),
                        backend=backend, fused=args.fused, p_dropout=args.dropout,
                        **_parse_attn_kwargs(args.attn_arg))
    optimizer = minitorch.Adam(model.parameters(), lr=args.lr)

    info = {
        "run_name": run_name, "args": vars(args), "env": env_info("cuda"),
        "params_total": count_params(model), "params_attn": attention_params(model),
        "cache_floats_per_token_per_layer": cache_floats_per_token_per_layer(model, backend),
        "vocab": vocab,
    }
    state = {
        "step": 0,
        "phase": 1,
        "phase2_step": 0,
        "phase1_end": None,
        "train_s": 0.0,
        "rng": np.random.default_rng(args.seed).bit_generator.state,
    }
    if args.resume and os.path.exists(os.path.join(run_dir, "ckpt.npz")):
        state = load_checkpoint(run_dir, model, optimizer, backend)
        print(f"resumed from {run_dir} at step {state['step']} (phase {state['phase']})")
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    with open(os.path.join(run_dir, "config.json" if state["step"] == 0 else f"config_resume{state['step']}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: info[k] for k in ("run_name", "params_total", "params_attn",
                                           "cache_floats_per_token_per_layer")}, indent=2))

    metrics_path = os.path.join(run_dir, "metrics.csv")
    while state["phase"] < 3:
        phase = state["phase"]
        train_loss, train_s, tok_s = train_steps(model, optimizer, rng, state, args, backend,
                                                 desc=f"phase {phase} from step {state['step'] + 1}")
        hits, _, val_s = eval_recall(model, val_len, val_pairs, val_seqs, args.seed + 1, backend)
        val = float(hits.mean())
        if phase == 1 and (val >= args.target or state["step"] >= args.phase1_steps):
            state["phase1_end"] = state["step"]
            if args.phase2_steps > 0:
                state["phase"] = 2
            else:
                state["phase"] = 3
        elif phase == 2 and state["phase2_step"] >= args.phase2_steps:
            state["phase"] = 3
        state["rng"] = rng.bit_generator.state
        row = {"step": state["step"], "phase": phase, "train_loss": round(train_loss, 4),
               "val_recall": round(val, 4), "lr": f"{optimizer.lr:.3g}", "train_time_s": round(train_s, 1),
               "train_tokens_per_s": round(tok_s, 1), "val_time_s": round(val_s, 1),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        new = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        save_checkpoint(run_dir, model, optimizer, state)
        print(f"step {state['step']} (phase {phase}): train {train_loss:.4f}  validation recall {val:.1%}  "
              f"{train_s / 60:.1f} min, {tok_s:.0f} tok/s", flush=True)
        if state["phase"] != phase:
            print(f"phase {phase} done at step {state['step']}", flush=True)

    summary = {**info}
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))
    if rows:
        summary["final_val_recall"] = float(rows[-1]["val_recall"])
    summary["steps"] = state["step"]
    summary["phase1_end"] = state["phase1_end"]
    summary["train_s"] = round(state["train_s"], 1)

    if not args.skip_eval:
        # use fixed seeds per length / pair count so every variant gets evaluated on the same sequences
        length_path = os.path.join(run_dir, "eval_length.csv")
        dist_path = os.path.join(run_dir, "eval_distance.csv")
        done = done_keys(length_path, "length")
        for seq_len in args.eval_lengths:
            if seq_len in done:
                continue
            hits, distances, eval_s = eval_recall(
                model, seq_len, eval_pairs_for_length, args.eval_seqs, 1000 + seq_len, backend
            )
            width = seq_len // distance_bins
            for lo in range(0, seq_len, width):
                sel = (distances >= lo) & (distances < lo + width)
                bin_recall = round(float(hits[sel].mean()), 4) if sel.any() else ""
                dist_row = {
                    "length": seq_len,
                    "distance_from": lo,
                    "distance_to": lo + width - 1,
                    "queries": int(sel.sum()),
                    "correct": int(hits[sel].sum()),
                    "recall": bin_recall,
                }
                append_row(dist_path, dist_row)

            # write the length summary row after the distance bins so resuming stays consistent
            ci_lo, ci_hi = bootstrap_recall(hits)
            len_row = {
                "length": seq_len,
                "pairs": eval_pairs_for_length,
                "queries": len(hits),
                "correct": int(hits.sum()),
                "recall": round(float(hits.mean()), 4),
                "ci95_lo": round(ci_lo, 4),
                "ci95_hi": round(ci_hi, 4),
                "time_s": round(eval_s, 1),
            }
            append_row(length_path, len_row)
            print(f"length {seq_len}: recall {hits.mean():.1%} [95% CI {ci_lo:.1%}, {ci_hi:.1%}]  "
                  f"({eval_s:.0f} s)", flush=True)

        pairs_path = os.path.join(run_dir, "eval_pairs.csv")
        done = done_keys(pairs_path, "pairs")
        for n_pairs in args.eval_pairs:
            if n_pairs in done:
                continue
            hits, _, eval_s = eval_recall(
                model, args.pairs_length, n_pairs, args.eval_seqs, 2000 + n_pairs, backend
            )
            ci_lo, ci_hi = bootstrap_recall(hits)
            pair_row = {
                "length": args.pairs_length,
                "pairs": n_pairs,
                "queries": len(hits),
                "correct": int(hits.sum()),
                "recall": round(float(hits.mean()), 4),
                "ci95_lo": round(ci_lo, 4),
                "ci95_hi": round(ci_hi, 4),
                "time_s": round(eval_s, 1),
            }
            append_row(pairs_path, pair_row)
            print(f"pairs {n_pairs}: recall {hits.mean():.1%} [95% CI {ci_lo:.1%}, {ci_hi:.1%}]", flush=True)

        recall_by_len = {}
        with open(length_path, newline="") as f:
            for r in csv.DictReader(f):
                recall_by_len[r["length"]] = float(r["recall"])
        summary["recall_by_length"] = recall_by_len

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
