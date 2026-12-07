# taken/modified from project/train_iwslt.py

import argparse
import csv
import json
import math
import os
import pickle
import random
import time
from functools import partial
import re
import datasets

import numpy as np
import tqdm
from transformers import AutoTokenizer

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps
from minitorch.kv_cache import inference_mode
from project.benchmark import ATTENTION_BUILDERS, _parse_attn_kwargs, attention_params, build_model, count_params, env_info, with_position_flag
from project.run_machine_translation import collate_batch, get_tokenizer, loss_fn

src, tgt = "prompt", "completion"
tasks = ("passkey", "needle")
names = ["Lily", "Tom", "Ben", "Sue", "Max", "Beep"]
favorites = {
    "color": ["red", "blue", "green", "yellow", "pink", "purple", "orange", "brown"],
    "animal": ["dog", "cat", "bird", "fish", "frog", "duck", "bear", "lion"],
    "fruit": ["apple", "banana", "pear", "grape", "cherry", "mango", "peach", "lemon"],
}


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------


# taken/modified from train_iwslt.py
def load_or_train_tokenizer(train_examples, vocab_size, runs_dir):
    tok_dir = os.path.join(runs_dir, f"tokenizer_vocab{vocab_size}")
    if not os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        os.makedirs(tok_dir, exist_ok=True)
        print(f"training tokenizer -> {tok_dir}")
        return get_tokenizer(train_examples, vocab_size, src, tgt, tok_dir)
    return AutoTokenizer.from_pretrained(tok_dir, eos_token=None, bos_token=None, pad_token=None, unk_token=None)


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


# taken/modified from train_iwslt.py
def save_checkpoint(run_dir, model, optimizer, epoch):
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
        pickle.dump({"epoch": epoch, "py_rng": random.getstate(), "np_rng": np.random.get_state()}, f)


# taken/modified from train_iwslt.py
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
    return meta["epoch"]


# ---------------------------------------------------------------------------
# train / eval
# ---------------------------------------------------------------------------


# taken/modified from train_iwslt.py
def train_epoch(model, optimizer, examples, collate_fn, args, desc):
    model.train()
    random.shuffle(examples)
    examples = examples[: args.samples_per_epoch]
    n_batches = math.ceil(len(examples) / args.batch_size)
    if args.max_steps:
        n_batches = min(n_batches, args.max_steps)

    losses, n_tokens = [], 0
    t_start = time.perf_counter()
    bar = tqdm.trange(n_batches, desc=desc, mininterval=5)
    for i in bar:
        batch = collate_fn(examples=examples[i * args.batch_size:(i + 1) * args.batch_size])
        optimizer.zero_grad()
        loss = loss_fn(batch=batch, model=model)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        n_tokens += int(np.prod(batch["input_ids"].shape))
        bar.set_postfix(loss=f"{losses[-1]:.3f}")
    elapsed = time.perf_counter() - t_start
    return float(np.mean(losses)), elapsed, n_tokens / elapsed


# taken/modified from train_iwslt.py
def eval_loss(model, examples, collate_fn, batch_size):
    total, weight = 0.0, 0.0
    with inference_mode(model):
        for i in range(0, len(examples), batch_size):
            batch = collate_fn(examples=examples[i:i + batch_size])
            logits = model(idx=batch["input_ids"])
            bs, l, c = logits.shape
            per_tok = minitorch.nn.softmax_loss(logits=logits.view(bs * l, c), target=batch["labels"].view(bs * l))
            w = batch["label_token_weights"].view(bs * l)
            total += (per_tok * w).sum().item()
            weight += w.sum().item()
    return total / weight


# taken/modified from greedy_translate in train_iwslt.py
def greedy_generate(model, tokenizer, prompt_text, max_len, backend):
    eos_tgt = tokenizer.vocab[f"<eos_{tgt}>"]
    prompt = tokenizer(f"{prompt_text}<eos_{src}>")["input_ids"][: max_len - 1]
    cache = model.init_cache(1, max_len)
    logits = model.step(minitorch.tensor_from_numpy(np.array([prompt], dtype=np.float32), backend=backend), cache)
    out = []
    while True:
        nxt = int(logits.to_numpy()[0, -1].argmax())
        if nxt == eos_tgt or cache.length >= max_len:
            break
        out.append(nxt)
        logits = model.step(minitorch.tensor_from_numpy(np.array([[nxt]], dtype=np.float32), backend=backend), cache)
    return tokenizer.decode(out)


# taken/modified from train_iwslt.py
def cache_floats_per_token_per_layer(model, backend):
    with inference_mode(model):
        cache = model.init_cache(1, 2)
        model.step(minitorch.tensor_from_numpy(np.zeros((1, 1), dtype=np.float32), backend=backend), cache)
    n_layers = len(model.transformer_layers())
    return cache.bytes_per_token() // 4 // n_layers


# ---------------------------------------------------------------------------
# tinystories data & tasks
# ---------------------------------------------------------------------------


def load_stories(n_train=300000):
    ds = datasets.load_dataset("roneneldan/TinyStories")
    train_texts = ds["train"][:n_train]["text"]
    val_texts = ds["validation"]["text"]
    return {"train": train_texts, "validation": val_texts}


def load_tokenizer(stories, vocab_size, runs_dir):
    examples = []
    for story in stories["train"][:100000]:
        examples.append({src: "", tgt: story})
    return load_or_train_tokenizer(examples, vocab_size, runs_dir)


def lm_examples(stories, n, max_len):
    examples = []
    # rough char threshold so after tokenization each chunk is long enough to fill max_len
    min_chars = 6 * max_len
    for _ in range(n):
        text = ""
        while len(text) < min_chars:
            story = random.choice(stories)
            text = text + story + f"<eos_{tgt}>"
        examples.append({src: "", tgt: text})
    return examples


def retrieval_example(task, stories, tokenizer, n_tokens, depth, rng=random):
    if task == "passkey":
        key = str(rng.randint(10000, 99999))
        needle = f"The pass key is {key}. Remember it. {key} is the pass key."
        question = "What is the pass key? The pass key is"
        answer = f" {key}"
    else:
        name = rng.choice(names)
        category = rng.choice(list(favorites.keys()))
        val = rng.choice(favorites[category])
        needle = f"{name}'s favorite {category} is {val}."
        question = f"What is {name}'s favorite {category}? {name}'s favorite {category} is"
        answer = f" {val}"

    # leave room for the needle and the question at the end
    reserved = len(tokenizer(f" {needle} {question}")["input_ids"])
    remaining = n_tokens - reserved

    sentences = []
    while remaining > 0:
        story = rng.choice(stories)
        cleaned = " ".join(story.split())
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        tok_lists = tokenizer([" " + s for s in parts])["input_ids"]
        for sentence, ids in zip(parts, tok_lists):
            remaining -= len(ids)
            if remaining < 0:
                break
            sentences.append(sentence)

    # place the needle at the requested depth fraction in the haystack
    insert_pos = round(depth * len(sentences))
    sentences.insert(insert_pos, needle)
    prompt_text = " ".join(sentences) + " " + question
    return {src: prompt_text, tgt: answer}


def retrieval_examples(stories, tokenizer, n, max_len, rng=random):
    examples = []
    for _ in range(n):
        task = rng.choice(tasks)
        ctx_len = rng.randint(max_len // 8, max_len - 16)
        depth = rng.random()
        ex = retrieval_example(task, stories, tokenizer, ctx_len, depth, rng)
        examples.append(ex)
    return examples


# taken/modified from parse_args in train_iwslt.py
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=["lm", "retrieval"])
    p.add_argument("--init-from", default=None, help="run folder for weights")
    p.add_argument("--attn", default="mha", choices=sorted(ATTENTION_BUILDERS))
    p.add_argument("--attn-arg", action="append", metavar="KEY=VALUE")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--samples-per-epoch", type=int, default=20000, help="sequences per epoch (new ones every epoch)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--seed", type=int, default=11111)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--val-samples", type=int, default=500, help="validation stories / questions (same for every run)")
    p.add_argument("--max-steps", type=int, default=0, help="cap steps per epoch (smoke tests)")
    p.add_argument("--runs-dir", default="runs/tinystories")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.attn_arg = with_position_flag(args.attn, args.attn_arg)
    return args


# taken/modified from main in train_iwslt.py
def main():
    args = parse_args()
    run_name = args.run_name or f"{args.task}_{default_run_name(args)}"
    run_dir = os.path.join(args.runs_dir, run_name)
    if os.path.exists(os.path.join(run_dir, "metrics.csv")) and not args.resume:
        raise SystemExit(f"{run_dir} already has results; use --resume or a new --run-name")
    os.makedirs(run_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    backend = minitorch.TensorBackend(CudaKernelOps)

    stories = load_stories()
    tokenizer = load_tokenizer(stories, args.vocab, args.runs_dir)
    collate_fn = partial(collate_batch, src_key=src, tgt_key=tgt, tokenizer=tokenizer,
                         model_max_length=args.max_len, backend=backend)
    if args.task == "lm":
        val_examples = []
        for story in stories["validation"][: args.val_samples]:
            val_examples.append({src: "", tgt: story})
    else:
        val_rng = random.Random(0)
        val_examples = retrieval_examples(
            stories["validation"], tokenizer, args.val_samples, args.max_len, val_rng
        )

    np.random.seed(args.seed)  # same init for every run of a given variant
    model = build_model(args.attn, args.vocab, args.n_embd, args.n_head, n_positions=args.max_len,
                        backend=backend, fused=args.fused, p_dropout=args.dropout,
                        **_parse_attn_kwargs(args.attn_arg))
    # optionally load weights from an earlier run (like initializing retrieval from lm)
    if args.init_from:
        ckpt = np.load(os.path.join(args.init_from, "ckpt.npz"))
        for name, p in model.named_parameters():
            p.update(minitorch.tensor_from_numpy(ckpt[f"param/{name}"], backend=backend))
    optimizer = minitorch.Adam(model.parameters(), lr=args.lr)

    info = {
        "run_name": run_name, "args": vars(args), "env": env_info("cuda"),
        "params_total": count_params(model), "params_attn": attention_params(model),
        "cache_floats_per_token_per_layer": cache_floats_per_token_per_layer(model, backend),
        "data_size": {k: len(v) for k, v in stories.items()},
    }
    start_epoch = 0
    if args.resume and os.path.exists(os.path.join(run_dir, "ckpt.npz")):
        start_epoch = load_checkpoint(run_dir, model, optimizer, backend) + 1
        print(f"resumed from {run_dir}, starting at epoch {start_epoch}")
    with open(os.path.join(run_dir, "config.json" if start_epoch == 0 else f"config_resume{start_epoch}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: info[k] for k in ("run_name", "params_total", "params_attn",
                                           "cache_floats_per_token_per_layer")}, indent=2))

    metrics_path = os.path.join(run_dir, "metrics.csv")
    for epoch in range(start_epoch, args.epochs):
        # generate fresh training examples for each epoch
        if args.task == "lm":
            train_examples = lm_examples(stories["train"], args.samples_per_epoch, args.max_len)
        else:
            train_examples = retrieval_examples(stories["train"], tokenizer, args.samples_per_epoch, args.max_len)
        train_loss, train_s, tok_s = train_epoch(model, optimizer, train_examples, collate_fn, args,
                                                 desc=f"epoch {epoch + 1}/{args.epochs}")
        t0 = time.perf_counter()
        val = eval_loss(model, val_examples, collate_fn, args.batch_size)
        row = {"epoch": epoch + 1, "train_loss": round(train_loss, 4), "val_loss": round(val, 4),
               "val_ppl": round(math.exp(val), 3), "train_time_s": round(train_s, 1),
               "train_tokens_per_s": round(tok_s, 1), "val_time_s": round(time.perf_counter() - t0, 1),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        new = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        save_checkpoint(run_dir, model, optimizer, epoch)
        print(f"epoch {epoch + 1}: train {train_loss:.4f}  val {val:.4f} (ppl {math.exp(val):.2f})  "
              f"{train_s / 60:.1f} min, {tok_s:.0f} tok/s", flush=True)

    summary = {**info}
    with open(metrics_path) as f:
        rows = list(csv.DictReader(f))
    if rows:
        summary["final_val_loss"] = float(rows[-1]["val_loss"])
        summary["final_val_ppl"] = float(rows[-1]["val_ppl"])
        summary["epochs_done"] = int(rows[-1]["epoch"])
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
