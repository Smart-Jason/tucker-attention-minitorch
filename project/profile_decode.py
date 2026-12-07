"""Where does the time of one cached decode step go?

Wraps every minitorch op (Function.apply) and the KV cache read/write, runs a few
cached decode steps for one attention variant and writes how many ops ran and how
much time went to each kind of op. Everything that is not an op or a cache access
(python glue, tensor creation, the embedding lookup on the host, ...) is "other".

    python -m project.profile_decode --attn tucker --attn-arg ranks=8,32,32 --batch 32 --ctx 1024
"""
import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

from minitorch import tensor_functions as tf
from minitorch import kv_cache as kvc
from minitorch.cpu_ops import get_backend
from minitorch.generation import _ids
from minitorch.kv_cache import inference_mode
from project import benchmark as B

# op name -> group used in the report
GROUP = {
    "MatMul": "matmul",
    "Attn_Softmax": "softmax/layernorm",
    "LayerNorm": "softmax/layernorm",
    "Permute": "layout",
    "View": "layout",
    "Copy": "layout",
}
GROUPS = ["matmul", "elementwise", "softmax/layernorm", "layout", "kv cache", "other"]


class Recorder:
    def __init__(self):
        self.on = False
        self.depth = 0
        self.n = defaultdict(int)
        self.t = defaultdict(float)

    def timed(self, group, fn, *a, **kw):
        if not self.on or self.depth:
            return fn(*a, **kw)
        self.depth += 1
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            self.t[group] += time.perf_counter() - t0
            self.n[group] += 1
            self.depth -= 1


REC = Recorder()


def patch():
    orig_apply = tf.Function.apply.__func__

    def apply(cls, *vals):
        return REC.timed(GROUP.get(cls.__name__, "elementwise"), orig_apply, cls, *vals)

    tf.Function.apply = classmethod(apply)

    for name in ("read", "write"):
        orig = getattr(kvc.LayerKVCache, name)

        def wrapped(self, *a, _orig=orig, **kw):
            return REC.timed("kv cache", _orig, self, *a, **kw)

        setattr(kvc.LayerKVCache, name, wrapped)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attn", default="mha")
    p.add_argument("--attn-arg", action="append")
    p.add_argument("--label", default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--vocab", type=int, default=10000)
    p.add_argument("--out", default="results/profile_decode.csv")
    a = p.parse_args()

    patch()
    backend = get_backend(prefer_cuda=True)
    # the profile in the report used learned position embeddings, pass --attn-arg rope=1 for rope
    attn_arg = list(a.attn_arg or [])
    if not any(x.startswith("rope=") for x in attn_arg):
        attn_arg.append("rope=0")
    kw = B._parse_attn_kwargs(attn_arg)
    np.random.seed(0)
    total = a.ctx + a.steps + 2
    model = B.build_model(a.attn, a.vocab, 256, 8, n_positions=total, backend=backend, fused=False, **kw)
    prompt = np.random.randint(0, a.vocab, size=(a.batch, a.ctx))

    with inference_mode(model):
        cache = model.init_cache(a.batch, total)
        logits = model.step(_ids(prompt, backend), cache)
        tok = logits.to_numpy()[:, -1, :].argmax(-1)
        # one untimed step as warmup
        logits = model.step(_ids(tok[:, None], backend), cache)
        tok = logits.to_numpy()[:, -1, :].argmax(-1)

        step_s = 0.0
        REC.on = True
        for _ in range(a.steps):
            t0 = time.perf_counter()
            logits = model.step(_ids(tok[:, None], backend), cache)
            step_s += time.perf_counter() - t0
            REC.on = False
            tok = logits.to_numpy()[:, -1, :].argmax(-1)
            REC.on = True
        REC.on = False

    s = a.steps
    row = {"label": a.label or a.attn, "attn": a.attn, "attn_args": ";".join(a.attn_arg or []),
           "batch": a.batch, "ctx": a.ctx, "step_ms": round(1000 * step_s / s, 2),
           "n_ops": round(sum(v for k, v in REC.n.items() if k != "kv cache") / s, 1)}
    timed = 0.0
    for g in GROUPS[:-1]:
        row[f"{g}_ms"] = round(1000 * REC.t[g] / s, 2)
        row[f"{g}_n"] = round(REC.n[g] / s, 1)
        timed += REC.t[g]
    row["other_ms"] = round(1000 * (step_s - timed) / s, 2)
    print(row, flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
