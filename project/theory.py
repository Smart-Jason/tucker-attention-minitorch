"""
Back-of-the-envelope numbers for each attention variant: KV cache per token and
attention weight count. Used to pick Tucker ranks that match GQA/MQA cache
sizes, and later to check the measured numbers from project/benchmark.py.

Formulas (per layer, biases ignored), following Table 1 of the Tucker
Attention paper (Klein et al. 2026):

  MHA          cache 2*d                   params 4*d^2
  GQA (n_kv)   cache 2*n_kv*d_h            params 2*d^2 + 2*d*n_kv*d_h
  MQA          = GQA with n_kv = 1
  Tucker sep.  cache 2*r3                  params 2*(H*r1 + d*r2 + d*r3 + r1*r2*r3)
  Tucker shared cache r3                   params 2*H*r1 + 2*d*r2 + d*r3 + 2*r1*r2*r3
               (pre- and post-softmax tensors use the same ranks)

Usage:
  python -m project.theory                 # default IWSLT model, markdown table
  python -m project.theory --ctx 2048 --batch 8
"""
import argparse
from dataclasses import dataclass


@dataclass
class Variant:
    name: str
    cache_floats: int   # per token per layer
    attn_params: int    # per layer


def variants(d: int, H: int):
    dh = d // H
    out = [Variant("MHA", 2 * d, 4 * d * d)]
    for n_kv in (4, 2):
        out.append(Variant(f"GQA (n_kv={n_kv})", 2 * n_kv * dh, 2 * d * d + 2 * d * n_kv * dh))
    out.append(Variant("MQA", 2 * dh, 2 * d * d + 2 * d * dh))
    for r1, r in ((8, 64), (8, 32), (8, 16), (4, 32)):
        if r1 > H:
            continue
        sep = 2 * (H * r1 + d * r + d * r + r1 * r * r)
        out.append(Variant(f"Tucker ({r1},{r},{r})", 2 * r, sep))
    shared = 2 * H * 8 + 2 * d * 64 + d * 64 + 2 * 8 * 64 * 64
    out.append(Variant("Tucker shared-KV (8,64,64)", 64, shared))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--bytes", type=int, default=4, help="bytes per element (fp32 = 4)")
    a = p.parse_args()

    vs = variants(a.n_embd, a.n_head)
    mha = vs[0]
    print(f"d={a.n_embd}, H={a.n_head}, layers={a.n_layers}, ctx={a.ctx}, batch={a.batch}, "
          f"{a.bytes} bytes/elem\n")
    print("| variant | cache floats / token / layer | cache vs MHA | KV cache @ ctx (MB) "
          "| attn params / layer | attn params vs MHA | attn weights, all layers (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for v in vs:
        cache_mb = v.cache_floats * a.n_layers * a.ctx * a.batch * a.bytes / 1e6
        params_mb = v.attn_params * a.n_layers * a.bytes / 1e6
        print(f"| {v.name} | {v.cache_floats} | {v.cache_floats / mha.cache_floats:.3f} "
              f"| {cache_mb:.2f} | {v.attn_params:,} | {v.attn_params / mha.attn_params:.3f} "
              f"| {params_mb:.2f} |")


if __name__ == "__main__":
    main()
