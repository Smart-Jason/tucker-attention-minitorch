import argparse
import json
import math
import os
import random
import time
from functools import partial

import numpy as np
import csv
from sacrebleu.metrics import BLEU

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps
from minitorch.kv_cache import inference_mode
from project.benchmark import _parse_attn_kwargs, build_model
from project.train_tinystories import SRC, TASKS, TGT, greedy_generate, load_stories, load_tokenizer, retrieval_example


def evaluate(run_dir, lengths, depths, n_samples):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    a = cfg["args"]
    out_path = os.path.join(run_dir, "retrieval.csv")

    random.seed(a["seed"])
    np.random.seed(a["seed"])
    backend = minitorch.TensorBackend(CudaKernelOps)
    stories = load_stories()
    tokenizer = load_tokenizer(stories, a["vocab"], os.path.dirname(run_dir.rstrip("/")))

    model = build_model(a["attn"], a["vocab"], a["n_embd"], a["n_head"], n_positions=a["max_len"],
                        backend=backend, fused=a["fused"], p_dropout=a["dropout"],
                        **_parse_attn_kwargs(a["attn_arg"]))
    ckpt = np.load(os.path.join(run_dir, "ckpt.npz"))
    for name, p in model.named_parameters():
        p.update(minitorch.tensor_from_numpy(ckpt[f"param/{name}"], backend=backend))
        
    rows = []
    with inference_mode(model):
        for task in TASKS:
            for n_tokens in lengths:
                for depth in depths:
                    rng = random.Random(f"{task} {n_tokens} {depth}")
                    correct, t0 = 0, time.perf_counter()
                    for _ in range(n_samples):
                        ex = retrieval_example(task, stories["validation"], tokenizer, n_tokens, depth, rng)
                        # the answer is at most 6 tokens, the rest of the cache is spare
                        gen = greedy_generate(model, tokenizer, ex[SRC], n_tokens + 16, backend)
                        correct += gen.split()[:1] == ex[TGT].split()
                    rows.append({"task": task, "length": n_tokens, "depth": depth, "samples": n_samples,
                                 "accuracy": correct / n_samples, "time_s": round(time.perf_counter() - t0, 1)})
                    print(f"{task:8s} length {n_tokens:5d} depth {depth:4.2f}: {correct}/{n_samples}", flush=True)

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_path)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048])
    p.add_argument("--depths", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    p.add_argument("--samples", type=int, default=20, help="questions per task, length and depth")
    p.add_argument("--skip-done", action="store_true", help="skip runs that already have this eval file")
    a = p.parse_args()
    for run_dir in a.run_dirs:
        if a.skip_done and os.path.exists(os.path.join(run_dir, "retrieval.csv")):
            print("already done:", run_dir)
            continue
        print("==", run_dir, flush=True)
        evaluate(run_dir, a.lengths, a.depths, a.samples)


if __name__ == "__main__":
    main()
