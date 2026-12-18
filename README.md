<div align="center">

# Tucker Approximate Attention: Implementation and Evaluation for Long-Context Scaling

**Jiesen Long · Soumil Gupta · Lucas Qin**

Carnegie Mellon University · 11-868 Large Language Model Systems, Fall 2026

[**Project page**](https://smart-jason.github.io/tucker-attention-minitorch/) · [**Results**](#results) · [**Code**](#repository-structure)

<img src="assets/cache_layout.png" width="85%">

*What one token stores in the KV cache of one layer, drawn to scale. MHA, GQA and MQA store per-head keys and values; Tucker attention stores two small latents shared by all heads; MLA stores one latent used as both keys and values.*

</div>

## Abstract

During autoregressive decoding, every step reads a key-value (KV) cache that grows linearly with the
context, so at long contexts the cache, not the weights, limits memory and decoding speed. Tucker
attention factorizes the attention weights with a Tucker decomposition and caches only low-rank latent
keys and values; multi-query, grouped-query and multi-head latent attention (MQA, GQA, MLA) are special
cases of it. We implement Tucker attention, MLA, GQA/MQA, rotary position embeddings (per-head and
latent-space RoPE) and a KV cache with incremental decoding in **MiniTorch**, and compare them with
multi-head attention (MHA) on IWSLT14 German–English translation, multi-query associative recall (MQAR)
up to 8192 tokens, and TinyStories language modeling with passkey and needle-in-a-haystack retrieval.

- Tucker attention shrinks the KV cache to **1/4–1/16** of MHA's (8.6 GB → 2.1–0.5 GB at batch 32 and 32k tokens).
- At the same cache size it **matches GQA with 20% fewer attention weights**, matches MQA, and reaches cache sizes that head sharing cannot.
- Compressed variants decode **up to 1.7× faster** than MHA on a laptop GPU and **up to 2.7×** on an H100, and train as fast as MHA.
- Inside the training window, every variant with at least 64 cached floats per token keeps **99–100% MQAR recall**; past it, 64-dimensional latent RoPE (Tucker (8,64,64), MLA) extrapolates best.
- Profiling shows why decoding is not 4–16× faster: what is left of a step is MiniTorch's **fixed cost per operation**.

## Method

For head $i$, the query/key projections form the pre-softmax matrix $W_i = W_i^Q (W_i^K)^\top$ and
the value/output projections form the post-softmax matrix $\widetilde W_i = (W_i^V W_i^O)^\top$.
Stacking over heads gives two tensors in $\mathbb{R}^{H\times d\times d}$, which Tucker attention
([Klein et al., 2026](https://proceedings.mlr.press/v306/klein26a.html)) factorizes as

$$
\mathcal{W} = \mathcal{C}\times_1 U_1 \times_2 U_2 \times_3 U_3, \qquad
\widetilde{\mathcal{W}} = \widetilde{\mathcal{C}}\times_1 \widetilde U_1 \times_2 \widetilde U_2 \times_3 \widetilde U_3 .
$$

The ranks $(r_1, r_2, r_3)$ compress the head, query/output and key/value modes. The keys $K = XU_3$
and values $V = X\widetilde U_3$ are shared by all heads, so the cache holds only $r_3 + s_3$ floats
per token and layer, instead of $2d$ for MHA.

| Variant | Tucker ranks | Cache (floats / token / layer) |
|---|---|---|
| MHA | $(H, d, d)$ | $2d$ |
| GQA with $n_{kv}$ KV heads | $(H, d, n_{kv} d_h)$ | $2 n_{kv} d_h$ |
| MQA | $(H, d, d_h)$ | $2 d_h$ |
| MLA | $(H, d, d_c)$ with $U_3 = \widetilde U_3$ (tied) | $d_c$ |
| Tucker | any $(r_1, r_2, r_3)$ | $r_3 + s_3$ |

## Results

All IWSLT14 runs and laptop benchmarks use a 4-layer decoder-only Transformer ($d = 256$, 8 heads)
trained and measured in MiniTorch on an RTX 5070 Ti Laptop GPU. The MQAR, TinyStories and H100
experiments use the same architecture with RoPE.

### KV cache size

Measured cache sizes match the formulas exactly for every variant.

<p align="center"><img src="assets/cache_memory.png" width="55%"></p>

### Translation quality at equal cache size (IWSLT14 De–En)

Validation loss on the full validation set (4512 sentences) and BLEU on 500 test sentences.

| Cache vs. MHA | Variant | Attn. params / layer | Val loss ↓ | BLEU ↑ |
|---|---|---:|---:|---:|
| 1 | MHA | 263k | 3.316 | 14.77 |
| 1/4 | GQA ($n_{kv}=2$) | 164k | 3.410 | 13.78 |
| 1/4 | **Tucker (8,64,64)** | **131k** | 3.417 | 14.18 |
| 1/4 | Tucker (8,128,64) | 230k | **3.354** | 14.38 |
| 1/4 | MLA ($d_c=128$) | 230k | 3.374 | 14.39 |
| 1/8 | MQA | 148k | 3.396 | 14.45 |
| 1/8 | Tucker (8,128,32) | 148k | 3.409 | 14.07 |
| 1/8 | Tucker (8,32,32) | 50k | 3.500 | 12.28 |
| 1/8 | Tucker (4,32,32) | 41k | 3.502 | 13.07 |
| 1/8 | MLA ($d_c=64$) | 181k | 3.436 | 13.23 |
| 1/16 | Tucker (8,16,16) | 21k | 3.593 | 12.02 |
| 1/16 | Tucker (8,192,16) | 156k | 3.540 | 12.65 |
| 1/16 | MLA ($d_c=32$) | 156k | 3.492 | 12.85 |

<p align="center"><img src="assets/quality.png" width="70%"></p>

### Decoding speed

Speedup over MHA at batch 32 and a 1024-token context.

| Variant | Cache vs. MHA | Laptop (MiniTorch) | H100 (MiniTorch + CUDA kernels) |
|---|---|---:|---:|
| GQA ($n_{kv}=2$) | 1/4 | 1.44× | 2.04× |
| Tucker (8,64,64) | 1/4 | 1.37× | 2.32× |
| MLA ($d_c=128$) | 1/4 | 1.43× | – |
| MQA | 1/8 | 1.60× | 2.69× |
| Tucker (8,32,32) | 1/8 | 1.45× | 2.66× |
| Tucker (4,32,32) | 1/8 | 1.47× | 2.46× |
| MLA ($d_c=64$) | 1/8 | 1.58× | – |
| Tucker (8,16,16) | 1/16 | 1.53× | 2.53× |
| MLA ($d_c=32$) | 1/16 | 1.68× | – |

<p align="center">
<img src="assets/decode_speedup.png" width="45%">
<img src="assets/decode_breakdown.png" width="50%">
</p>

**Why not 4–16×?** Fitting the step time as $t = a + bN$ over context length $N$ shows that MHA has a
fixed cost of $a = 271$ ms per step and only $b = 0.24$ ms per cached token. At 1024 tokens only about
half of the step depends on the cache, so even a variant with no cache at all could be at most 1.9×
faster here. In MiniTorch every operation copies its inputs to the GPU and back, so the number of
operations per step (381 for MHA, 469 for Tucker) matters as much as the cache size.

### Long-context retrieval (MQAR)

Recall (%) on multi-query associative recall with 32 key-value pairs, mean over 3 seeds. Models are
trained up to 2048 tokens; 4096 and 8192 are beyond the training window.

| Variant | Cache | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|
| MHA | 512 | 100.0 | 70.2 | 33.1 |
| GQA ($n_{kv}=2$) | 128 | 99.9 | 68.7 | 32.1 |
| **Tucker (8,64,64)** | 128 | 99.7 | **78.4** | **38.1** |
| MQA | 64 | 99.8 | 69.6 | 32.4 |
| MLA ($d_c=64$) | 64 | 99.9 | 74.5 | 35.1 |
| Tucker (8,32,32) | 64 | 99.8 | 67.3 | 32.0 |
| Tucker (4,32,32) | 64 | 99.4 | 66.6 | 30.8 |
| Tucker (8,16,16)* | 32 | 77.4 | 42.1 | 19.7 |

\* Mean over the 5 of 7 seeds that converged.

<p align="center"><img src="assets/mqar_main.png" width="85%"></p>

*(a) Recall vs. context length; the shaded area is beyond the 2048-token training window. (b) Recall vs. distance between the stored value and its query at 8192 tokens: every variant is near-perfect up to the training distance and drops past it, which points to RoPE extrapolation rather than cache capacity.*

### TinyStories, passkey and needle-in-a-haystack

Validation loss after 261M training tokens (5 seeds) and exact-match retrieval accuracy (10 seeds).
Models are fine-tuned on prompts up to 512 tokens.

| Variant | Cache | LM loss ↓ | Passkey @1024 | Needle @2048 |
|---|---:|---:|---:|---:|
| MHA | 512 | 1.567 | 53 | 70 |
| GQA ($n_{kv}=2$) | 128 | 1.614 | 39 | 28 |
| Tucker (8,64,64) | 128 | 1.628 | 48 | 71 |
| MQA | 64 | 1.629 | 39 | 40 |
| MLA ($d_c=64$) | 64 | 1.628 | **80** | **94** |
| Tucker (8,32,32) | 64 | 1.719 | 33 | 33 |
| Tucker (4,32,32) | 64 | 1.742 | 19 | 36 |
| Tucker (8,16,16) | 32 | 1.838 | 28 | 16 |

<p align="center">
<img src="assets/ts_lm.png" width="38%">
<img src="assets/retrieval_main.png" width="60%">
</p>

*Left: TinyStories validation loss during training (5-seed mean). Right: passkey and needle-in-a-haystack accuracy vs. prompt length (10-seed mean); prompts longer than 512 tokens were never seen in fine-tuning.*

## What we built

- **KV cache and incremental decoding** for MiniTorch with a generic interface: each attention module decides what it caches (`minitorch/kv_cache.py`, `minitorch/generation.py`).
- **Attention variants**: GQA/MQA (`modules_gqa.py`), Tucker attention (`modules_tucker.py`) and MLA with absorbed projections (`modules_mla.py`).
- **RoPE**, per-head and in the latent space, with a CUDA kernel (`minitorch/rope.py`, `src/latent_rope.cu`), and a **fused Tucker decoding kernel** (`src/tucker_decode.cu`).
- **Tests**: a NumPy reference of Tucker attention that checks MHA, GQA, MQA and MLA are special cases of it, and cached vs. full-forward checks for every variant.
- **MiniTorch optimizations**: shared storage for views, faster one-hot embeddings and a host-side Adam update, making a training step 1.9× faster.

## Repository structure

| Folder | Contents |
|---|---|
| `minitorch/` | The MiniTorch library from the course assignments plus our additions (KV cache, generation, attention variants, RoPE). `cuda_kernels/` holds the compiled kernels. |
| `src/` | CUDA source: the assignment kernels (matmul, softmax, layer norm) and our latent RoPE and fused Tucker decoding kernels. |
| `project/` | Experiment scripts: benchmarks, IWSLT14 training and evaluation, MQAR and TinyStories / retrieval experiments, decode profiling, plotting, and the NumPy reference of Tucker attention. |
| `tests/` | Unit tests for the KV cache, every attention variant, Tucker vs. the NumPy reference, MLA, RoPE and the optimizer, plus the original assignment tests. |
| `kernel_tests/` | Tests for the fused softmax and layer norm kernels (from the assignment). |
| `results/` | Raw benchmark numbers (CSV) behind the results above. |
| `runs/` | Logs and summaries of the IWSLT14 training runs (metrics per epoch, BLEU, generations). |
| `scripts/` | Shell scripts for setting up GPU machines and running the experiment batches. |
| `docs/` | The project page (`index.html`) and our experiment plan from the middle of the project. |
| `assets/` | Figures used in this README. |

## Citation

```bibtex
@misc{long2026tuckerminitorch,
  title  = {Tucker Approximate Attention: Implementation and Evaluation for Long-Context Scaling},
  author = {Long, Jiesen and Gupta, Soumil and Qin, Lucas},
  year   = {2026},
  note   = {Course project, 11-868 Large Language Model Systems, Carnegie Mellon University},
  url    = {https://github.com/Smart-Jason/tucker-attention-minitorch}
}
```

## Acknowledgements

This project builds on the MiniTorch framework from the 11-868 course assignments and on the Tucker
attention paper by Klein et al. (ICML 2026). We thank the 11-868 teaching staff for their feedback.

## License

MIT, see [LICENSE](LICENSE).
