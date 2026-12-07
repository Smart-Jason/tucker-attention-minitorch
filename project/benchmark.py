"""
Speed / memory benchmarks for the attention variants (MHA, GQA, MQA, Tucker, MLA).

Two modes:

  decode : random-weight DecoderLM, prefill a prompt of length ctx, then time
           single-token decode steps with the KV cache. Also times the no-cache
           baseline (full forward over ctx + 1 tokens) for the same context.
  train  : time forward (loss) and backward of one training step.

Weights don't need to be trained for any of this: timing and memory only
depend on tensor shapes.

Examples:
  python -m project.benchmark decode --attn mha --ctx 64 128 256 512 1024
  python -m project.benchmark train  --attn mha --seq 40 128 256 --batch 32
  python -m project.benchmark decode --attn tucker --fused --attn-arg ranks=8,32,32
  python -m project.benchmark decode --attn mha --attn-arg rope=0   # og instead of RoPE

Results are appended to a CSV (results/<mode>.csv by default).

Adding a new attention variant: write a builder function and put it in
ATTENTION_BUILDERS (or call register_attention). The builder is called as
builder(n_embd, n_head, backend, fused, p_dropout=..., **attn_args). The module needs the same
forward(x) as MultiHeadAttention, plus init_cache(layer_cache) and
step(x, layer_cache) for decode mode.
"""
import argparse
import csv
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime
from typing import Callable, Dict, List

import numpy as np

import minitorch
from minitorch.cpu_ops import get_backend
from minitorch.generation import _ids
from minitorch.kv_cache import inference_mode

# ---------------------------------------------------------------------------
# attention variants
# ---------------------------------------------------------------------------


def _build_mha(n_embd, n_head, backend, fused, p_dropout=0.0, use_rope=False, **kw):
    return minitorch.MultiHeadAttention(
        n_embd, n_head, causal=True, p_dropout=p_dropout, bias=True,
        backend=backend, use_rope=use_rope, use_fused_kernel=fused,
    )
    
def _build_gqa(n_embd, n_head, backend, fused, p_dropout=0.0, n_kv=None, use_rope=False, **kw):
    if not n_kv: raise ValueError("n_kv arg not provided! Use '--attn-arg n_kv=__'")
    return minitorch.GroupedQueryAttention(
        n_embd, n_head, n_kv=n_kv, causal=True, p_dropout=p_dropout, bias=True,
        backend=backend, use_rope=use_rope, use_fused_kernel=fused,
    )
    
def _build_mqa(n_embd, n_head, backend, fused, p_dropout=0.0, use_rope=False, **kw):
    return minitorch.GroupedQueryAttention(
        n_embd, n_head, n_kv=1, causal=True, p_dropout=p_dropout, bias=True,
        backend=backend, use_rope=use_rope, use_fused_kernel=fused,
    )


ROPE_ATTENTION_VARIANTS = ("mha", "gqa", "mqa", "tucker", "mla")

def with_position_flag(attn: str, attn_arg: List[str] | None) -> List[str]: # rope documentation
    attn_arg = list(attn_arg or [])
    if attn in ROPE_ATTENTION_VARIANTS and not any(pair.startswith("rope=") for pair in attn_arg):
        attn_arg.append("rope=1")
    return attn_arg


def _build_tucker(
    n_embd: int, n_head: int,
    backend: minitorch.TensorBackend, fused: bool,
    p_dropout: float = 0.0,
    ranks: tuple[int, int, int] = (8, 32, 32),
    ranks_post: tuple[int, int, int] | None = None,
    use_rope: bool = False,
    use_fused_decode: bool | None = None,
    bias: bool = True,
) -> minitorch.TuckerAttention:
    # --attn-arg ranks=8,64,64 (pre-softmax) [ranks_post=... for the post-softmax tensor, default same]
    # bias=1 like the other variants (all the trained tucker checkpoints have the output bias), bias=0 drops it.
    # the fused decode kernel (tucker_decode.so from compile_cuda.sh) follows --fused,
    # --attn-arg use_fused_decode=0 turns it off
    # no **kw on purpose, a misspelled --attn-arg should fail instead of being ignored
    return minitorch.TuckerAttention(
        n_embd, n_head,
        ranks = tuple(ranks),
        ranks_post = tuple(ranks_post) if ranks_post else None,
        causal = True,
        p_dropout = p_dropout,
        bias = bias,
        backend = backend,
        use_fused_kernel = fused,
        use_latent_rope = use_rope,
        use_fused_decode = use_fused_decode
    )

def _build_mla(n_embd, n_head, backend, fused, p_dropout=0.0, d_c=64, use_rope=False, **kw):
    # --attn-arg d_c=64 (latent width = cache floats per token per layer)
    return minitorch.MultiHeadLatentAttention(
        n_embd, n_head, d_c=d_c, causal=True, p_dropout=p_dropout, bias=True,
        backend=backend, use_rope=use_rope, use_fused_kernel=fused,
    )


ATTENTION_BUILDERS: Dict[str, Callable] = {
    "mha": _build_mha,
    "gqa": _build_gqa,
    "mqa": _build_mqa,
    "tucker": _build_tucker,
    "mla": _build_mla,
}


def register_attention(name: str, builder: Callable) -> None:
    ATTENTION_BUILDERS[name] = builder


def build_model(attn: str, n_vocab: int, n_embd: int, n_head: int, n_positions: int,
                backend, fused: bool, p_dropout: float = 0.0, **attn_kwargs):
    """DecoderLM with every layer's attention replaced by the requested variant."""
    use_rope = (attn_kwargs.pop("rope", 1) == 1) and (attn in ROPE_ATTENTION_VARIANTS)
    if use_rope:
        attn_kwargs["use_rope"] = True

    model = minitorch.DecoderLM(
        n_vocab=n_vocab, n_embd=n_embd, n_head=n_head, n_positions=n_positions,
        p_dropout=p_dropout, backend=backend, use_fused_kernel=fused,
        use_rope=use_rope,
    )
    if attn != "mha":
        builder = ATTENTION_BUILDERS[attn]
        for layer in model.transformer_layers():
            # pass the dropout through so a swapped-in attention gets the same
            # attention dropout as the built-in MHA during training
            layer.attention = builder(n_embd, n_head, backend, fused, p_dropout=p_dropout, **attn_kwargs)
    return model


def count_params(module) -> int:
    return int(sum(np.prod(p.value.shape) for p in module.parameters()))


def attention_params(model) -> int:
    return sum(count_params(layer.attention) for layer in model.transformer_layers())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _run(cmd: List[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def env_info(backend_name: str) -> Dict[str, str]:
    """Where/what a result came from, so rows from different machines and code
    versions don't get mixed up later."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = _run(["git", "-C", repo, "rev-parse", "--short", "HEAD"])
    dirty = _run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"])
    gpu, driver = "", ""
    if backend_name == "cuda":
        line = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
        if line:
            gpu, _, driver = (s.strip() for s in line.splitlines()[0].partition(","))
    nvcc = _run(["nvcc", "--version"])
    cuda = nvcc.rsplit("release", 1)[-1].split(",")[0].strip() if "release" in nvcc else ""
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "gpu": gpu or ("cpu" if backend_name == "cpu" else "unknown"),
        "driver": driver,
        "cuda": cuda,
        "python": platform.python_version(),
        "commit": commit + ("+dirty" if dirty else ""),
    }


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)


def _append_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    if not new_file:
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(rows[0].keys()):
            raise SystemExit(f"{path} has different columns; use --out to write a new file")
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _print_rows(rows: List[dict], cols: List[str]) -> None:
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.rjust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).rjust(widths[c]) for c in cols))


def _parse_attn_kwargs(pairs: List[str]) -> dict:
    """--attn-arg key=value (ints/floats parsed, comma lists -> tuples)."""
    out = {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        parts = value.split(",")
        parsed = []
        for p in parts:
            try:
                parsed.append(int(p))
            except ValueError:
                try:
                    parsed.append(float(p))
                except ValueError:
                    parsed.append(p)
        out[key] = tuple(parsed) if len(parsed) > 1 else parsed[0]
    return out


# ---------------------------------------------------------------------------
# decode benchmark
# ---------------------------------------------------------------------------


def bench_decode(args, backend) -> List[dict]:
    attn_kwargs = _parse_attn_kwargs(args.attn_arg)
    max_ctx = max(args.ctx)
    rows = []

    for ctx in args.ctx:
        total = ctx + args.steps

        np.random.seed(args.seed)
        model = build_model(
            args.attn, args.vocab, args.n_embd, args.n_head,
            n_positions=max_ctx + args.steps, backend=backend, fused=args.fused,
            **attn_kwargs,
        )
        prompt = np.random.randint(0, args.vocab, size=(args.batch, ctx))

        with inference_mode(model):
            # warmup (numba JIT on CPU, cuda context / allocator on GPU)
            for _ in range(args.warmup):
                c = model.init_cache(args.batch, total)
                model.step(_ids(prompt[:, : min(ctx, 8)], backend), c)
                model.step(_ids(prompt[:, :1], backend), c)

            cache = model.init_cache(args.batch, total)
            t0 = time.perf_counter()
            logits = model.step(_ids(prompt, backend), cache)
            prefill_s = time.perf_counter() - t0
            next_tok = logits.to_numpy()[:, -1, :].argmax(-1)

            decode_s = []
            for _ in range(args.steps):
                t0 = time.perf_counter()
                logits = model.step(_ids(next_tok[:, None], backend), cache)
                decode_s.append(time.perf_counter() - t0)
                next_tok = logits.to_numpy()[:, -1, :].argmax(-1)

            # no-cache baseline: generating the token after a ctx-long prefix
            # means running the full forward over ctx + 1 tokens
            nocache_s = []
            if not args.skip_nocache:
                seq = np.concatenate([prompt, next_tok[:, None]], axis=1)
                for _ in range(args.nocache_reps):
                    t0 = time.perf_counter()
                    model(idx=_ids(seq, backend))
                    nocache_s.append(time.perf_counter() - t0)

        decode_med = statistics.median(decode_s)
        row = {
            "attn": args.attn,
            "attn_args": ";".join(args.attn_arg or []),
            "backend": args.backend_name,
            "fused": int(args.fused),
            "batch": args.batch,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "ctx": ctx,
            "prefill_ms": _ms(prefill_s),
            "decode_ms": _ms(decode_med),
            "decode_ms_mean": _ms(statistics.mean(decode_s)),
            "nocache_ms": _ms(statistics.median(nocache_s)) if nocache_s else "",
            "cache_speedup": round(statistics.median(nocache_s) / decode_med, 2) if nocache_s else "",
            "cache_bytes_per_token": cache.bytes_per_token(),
            # cache size holding exactly ctx tokens (all layers, whole batch)
            "cache_mb": round(cache.bytes_per_token() * ctx / 1e6, 3),
            "params_total": count_params(model),
            "params_attn": attention_params(model),
        }
        rows.append(row)
        _append_csv(args.out_path, [{**args.env, **row}])  # save as we go
        print(f"ctx={ctx:>5}  prefill {row['prefill_ms']:>9} ms  decode {row['decode_ms']:>8} ms/tok"
              f"  no-cache {row['nocache_ms']:>9} ms  cache {row['cache_mb']} MB", flush=True)
    return rows


# ---------------------------------------------------------------------------
# training-step benchmark
# ---------------------------------------------------------------------------


def bench_train(args, backend) -> List[dict]:
    attn_kwargs = _parse_attn_kwargs(args.attn_arg)
    rows = []
    for seq in args.seq:
        np.random.seed(args.seed)
        model = build_model(
            args.attn, args.vocab, args.n_embd, args.n_head, n_positions=seq,
            backend=backend, fused=args.fused, p_dropout=0.0, **attn_kwargs,
        )
        model.train()
        params = model.parameters()

        fwd, bwd = [], []
        for rep in range(args.warmup + args.reps):
            idx = np.random.randint(0, args.vocab, size=(args.batch, seq))
            labels = np.random.randint(0, args.vocab, size=(args.batch * seq,))
            for p in params:
                p.value.grad = None

            t0 = time.perf_counter()
            logits = model(idx=_ids(idx, backend))
            loss = minitorch.nn.softmax_loss(
                logits=logits.view(args.batch * seq, args.vocab),
                target=_ids(labels, backend),
            ).sum() / (args.batch * seq)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()

            if rep >= args.warmup:
                fwd.append(t1 - t0)
                bwd.append(t2 - t1)

        f_med, b_med = statistics.median(fwd), statistics.median(bwd)
        row = {
            "attn": args.attn,
            "attn_args": ";".join(args.attn_arg or []),
            "backend": args.backend_name,
            "fused": int(args.fused),
            "batch": args.batch,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "seq": seq,
            "fwd_ms": _ms(f_med),
            "bwd_ms": _ms(b_med),
            "step_ms": _ms(f_med + b_med),
            "tokens_per_s": round(args.batch * seq / (f_med + b_med), 1),
            "params_total": count_params(model),
            "params_attn": attention_params(model),
        }
        rows.append(row)
        _append_csv(args.out_path, [{**args.env, **row}])  # save as we go
        print(f"seq={seq:>5}  fwd {row['fwd_ms']:>9} ms  bwd {row['bwd_ms']:>9} ms"
              f"  {row['tokens_per_s']} tok/s", flush=True)
    return rows


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["decode", "train"])
    p.add_argument("--attn", default="mha", choices=sorted(ATTENTION_BUILDERS))
    p.add_argument("--attn-arg", action="append", metavar="KEY=VALUE",
                   help="extra args for the attention builder, e.g. ranks=8,32,32 (repeatable)")
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--vocab", type=int, default=10000)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--fused", action="store_true", help="use the fused softmax/layernorm kernels (and tucker's fused decode kernel)")
    p.add_argument("--cpu", action="store_true", help="force the CPU backend")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--out", default=None, help="CSV to append to (default results/<mode>.csv)")
    # decode
    p.add_argument("--ctx", type=int, nargs="+", default=[64, 128, 256, 512])
    p.add_argument("--steps", type=int, default=16, help="decode steps timed per context")
    p.add_argument("--nocache-reps", type=int, default=3)
    p.add_argument("--skip-nocache", action="store_true")
    # train
    p.add_argument("--seq", type=int, nargs="+", default=[40, 128, 256])
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    args.attn_arg = with_position_flag(args.attn, args.attn_arg)
    return args


def main():
    args = parse_args()
    import numba
    use_cuda = not args.cpu and numba.cuda.is_available()
    backend = get_backend(prefer_cuda=use_cuda)
    args.backend_name = "cuda" if use_cuda else "cpu"
    if args.fused and args.backend_name == "cpu":
        raise SystemExit("--fused needs the CUDA backend")

    print(f"[{args.mode}] attn={args.attn} backend={args.backend_name} fused={args.fused} "
          f"batch={args.batch} n_embd={args.n_embd} n_head={args.n_head}", flush=True)
    args.env = env_info(args.backend_name)
    print("env:", ", ".join(f"{k}={v}" for k, v in args.env.items()), flush=True)
    args.out_path = args.out or os.path.join("results", f"{args.mode}.csv")
    # rows are appended to the CSV one by one, so a crash midway keeps what finished
    rows = bench_decode(args, backend) if args.mode == "decode" else bench_train(args, backend)
    print(f"\nwrote {len(rows)} rows to {args.out_path}")


if __name__ == "__main__":
    # go through the imported module, so variants added with register_attention from
    # other modules end up in the same ATTENTION_BUILDERS as `python -m` sees
    from project import benchmark
    benchmark.main()
