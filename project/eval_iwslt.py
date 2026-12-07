"""
Bigger evaluation of a finished E3 run, from its checkpoint (no retraining):

  - val loss on the whole validation split (train_iwslt only uses the first 1000)
  - BLEU on the first N test sentences (default 500; train_iwslt uses 100, which
    is too noisy to tell close variants apart), with a 95% bootstrap interval

  python -m project.eval_iwslt runs/mha_lr0.002_seed11111_fused
  python -m project.eval_iwslt runs/*_lr0.002_seed11111_fused --bleu-samples 500

Writes eval_test<N>.json and generations_test<N>.jsonl into the run folder.
The first 100 test sentences are the same ones train_iwslt scores, so the
BLEU there should match summary.json exactly (printed as a sanity check).
"""
import argparse
import json
import math
import os
import random
import time
from functools import partial

import numpy as np
from sacrebleu.metrics import BLEU

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps
from project.benchmark import _parse_attn_kwargs, build_model, env_info
from project.run_machine_translation import collate_batch, get_dataset
from project.train_iwslt import SRC, TGT, eval_bleu, eval_loss, load_or_train_tokenizer


def bootstrap_bleu(gens, refs, n_boot=1000, seed=0):
    """95% interval of corpus BLEU from resampling sentences with replacement."""
    rng = np.random.default_rng(seed)
    n, scores = len(gens), []
    bleu = BLEU()
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(bleu.corpus_score([gens[i] for i in idx], [[refs[i] for i in idx]]).score)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def evaluate(run_dir, n_test, val_all=True):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    a = cfg["args"]
    out_path = os.path.join(run_dir, f"eval_test{n_test}.json")

    random.seed(a["seed"])
    np.random.seed(a["seed"])
    backend = minitorch.TensorBackend(CudaKernelOps)
    dataset, src_key, tgt_key = get_dataset("bbaaaa/iwslt14-de-en-preprocess", a["max_len"], n_test=n_test)
    tokenizer = load_or_train_tokenizer(dataset["train"], a["vocab"], os.path.dirname(run_dir.rstrip("/")))
    collate_fn = partial(collate_batch, src_key=src_key, tgt_key=tgt_key, tokenizer=tokenizer,
                         model_max_length=a["max_len"], backend=backend)

    # runs from before rope was added have no rope= arg and were trained with learned position
    # embeddings, build_model now defaults to rope so turn it off for those
    attn_arg = list(a["attn_arg"] or [])
    if not any(x.startswith("rope=") for x in attn_arg):
        attn_arg.append("rope=0")
    model = build_model(a["attn"], a["vocab"], a["n_embd"], a["n_head"], n_positions=a["max_len"],
                        backend=backend, fused=a["fused"], p_dropout=a["dropout"],
                        **_parse_attn_kwargs(attn_arg))
    ckpt = np.load(os.path.join(run_dir, "ckpt.npz"))
    for name, p in model.named_parameters():
        p.update(minitorch.tensor_from_numpy(ckpt[f"param/{name}"], backend=backend))

    val = dataset["validation"] if val_all else dataset["validation"][: a["val_samples"]]
    t0 = time.perf_counter()
    val_loss = float(eval_loss(model, val, collate_fn, a["batch_size"]))
    val_s = time.perf_counter() - t0
    print(f"val loss {val_loss:.4f} on {len(val)} sentences ({val_s:.0f} s)", flush=True)

    test = dataset["test"]
    bleu, gens, bleu_s = eval_bleu(model, tokenizer, test, a["max_len"], backend)
    refs = [ex[TGT] for ex in test]
    lo, hi = bootstrap_bleu(gens, refs)
    bleu100 = BLEU().corpus_score(gens[:100], [refs[:100]]).score
    print(f"BLEU {bleu:.2f} [95% CI {lo:.2f}, {hi:.2f}] on {len(test)} sentences ({bleu_s:.0f} s); "
          f"first 100: {bleu100:.2f}", flush=True)

    with open(os.path.join(run_dir, "summary.json")) as f:
        old = json.load(f).get("bleu")
    if old is not None and abs(old - round(bleu100, 2)) > 0.01:
        print(f"warning: BLEU on the first 100 ({bleu100:.2f}) differs from summary.json ({old})")

    result = {
        "run_name": cfg["run_name"], "env": env_info("cuda"),
        "val_loss": round(val_loss, 4), "val_ppl": round(math.exp(val_loss), 3), "val_sentences": len(val),
        "bleu": round(bleu, 2), "bleu_ci95": [round(lo, 2), round(hi, 2)], "test_sentences": len(test),
        "bleu_first100": round(bleu100, 2), "bleu_time_s": round(bleu_s, 1),
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(run_dir, f"generations_test{n_test}.jsonl"), "w") as f:
        for ex, g in zip(test, gens):
            f.write(json.dumps({"src": ex[SRC], "ref": ex[TGT], "gen": g}, ensure_ascii=False) + "\n")
    print("wrote", out_path)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--bleu-samples", type=int, default=500)
    p.add_argument("--skip-done", action="store_true", help="skip runs that already have this eval file")
    a = p.parse_args()
    for run_dir in a.run_dirs:
        if a.skip_done and os.path.exists(os.path.join(run_dir, f"eval_test{a.bleu_samples}.json")):
            print("already done:", run_dir)
            continue
        print("==", run_dir, flush=True)
        evaluate(run_dir, a.bleu_samples)


if __name__ == "__main__":
    main()
