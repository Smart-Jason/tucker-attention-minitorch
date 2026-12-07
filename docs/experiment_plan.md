# Experiment plan (draft, open to changes)

Goal of this doc: agree on what we run and what we compare, so all our numbers end up in the same tables and plots for the report.

## Research questions

1. **Systems:** how much KV cache and attention weight memory does Tucker attention save vs MHA / GQA / MQA, and does that turn into faster decoding in MiniTorch?
2. **Quality:** how much translation quality (val loss / BLEU on IWSLT14 de-en) do we give up for it?
3. **Long context (optional, see open questions):** how does retrieval accuracy change with Tucker rank as the context gets longer? The paper only evaluates at N = 4096 and doesn't look at this.

## Model setup (same for every variant)

The IWSLT DecoderLM from `project/run_machine_translation.py`: d = 256, H = 8 heads (d_h = 32), 4 layers, vocab 10k, learned position embeddings (no RoPE, so we don't need the paper's latent RoPE), fp32.

## Variants and expected sizes

From `python -m project.theory` (per layer, biases ignored; KV cache at ctx = 1024, batch 1, all 4 layers):

| variant | cache floats / token / layer | cache vs MHA | KV cache @ 1024 (MB) | attn params / layer | params vs MHA |
|---|---:|---:|---:|---:|---:|
| MHA | 512 | 1.000 | 8.39 | 262,144 | 1.000 |
| GQA (n_kv=2) | 128 | 0.250 | 2.10 | 163,840 | 0.625 |
| MQA | 64 | 0.125 | 1.05 | 147,456 | 0.562 |
| Tucker (8,64,64) | 128 | 0.250 | 2.10 | 131,200 | 0.500 |
| Tucker (8,32,32) | 64 | 0.125 | 1.05 | 49,280 | 0.188 |
| Tucker (8,16,16) | 32 | 0.062 | 0.52 | 20,608 | 0.079 |
| Tucker (4,32,32) | 64 | 0.125 | 1.05 | 41,024 | 0.156 |

Ranks are (r1, r2, r3) = (head, query/output, key/value), with the same ranks for the pre- and post-softmax tensors and separate K / V latents. The MHA / GQA / MQA numbers match the attention-parameter column in our midterm Table 1 (4.21 / 2.63 / 2.37 MB, which include biases), so the formulas check out.

## How we compare

- **Main comparison is at equal KV cache size**, since that's the point of Tucker:
  - Tucker (8,64,64) vs GQA (n_kv=2): same cache, Tucker has ~20% fewer attention params
  - Tucker (8,32,32) vs MQA: same cache, Tucker has ~1/3 of MQA's attention params
  - Tucker (8,16,16): smaller cache than anything else, shows how far it can be pushed
  - Tucker (4,32,32): ablation that also compresses the head mode (GQA/MQA can't do this)
- Second view: quality vs cache size (and vs attention params) for all variants on one plot.
- Everything else identical: same training script and commit, seed 11111, lr 0.002 (see note below), batch 128, samples_per_epoch 20000, max length 40, dropout 0.1, same number of epochs.
- Params and cache size always reported next to the quality numbers.

**Note on the learning rate (11/29):** the first full MHA run with the HW default lr 0.02 got stuck at val loss ~5.5 for all 5 epochs and BLEU ~1 (it basically only outputs common words like "and" / "so"). It's not a bug in the model: loss and gradients of the whole DecoderLM match a PyTorch copy of the same model with the same weights (rel. error ~2e-6), and the PyTorch copy also gets stuck at lr 0.02. Quick sweep (PyTorch copy, same init/data/Adam, val loss after 5 epochs): 0.02 -> ~5.3, 0.005 -> 3.54, **0.002 -> 3.33**, 0.001 -> 3.62, 0.0005 -> 3.99. So we use lr 0.002 for every variant (now the default in `train_iwslt.py`). The old lr 0.02 run is kept as `runs/mha_seed11111_fused`.

## Experiments

| id | what | how |
|---|---|---|
| E0 | correctness | unit tests: cached decoding == full forward for every variant (`tests/test_attention_variants.py`); Tucker with full ranks should behave like MHA |
| E1 | decode speed + cache size | `python -m project.benchmark decode --attn <v> --ctx 64 256 1024 2048`, batch 1 / 8 / 16 |
| E2 | training step speed | `python -m project.benchmark train --attn <v> --seq 40 128 256 --batch 32` (seq 512 at batch 32 runs out of host RAM) |
| E3 | IWSLT quality | `python -m project.train_iwslt --attn <v> [--attn-arg ranks=8,32,32] --fused`: same epochs for every variant (5 if time allows), val loss every epoch, BLEU on the test split with greedy KV-cache decoding. Resumable (`--resume`); results in `runs/<variant>_seed<seed>/` |
| E4 | long-context retrieval (optional) | small model on a passkey / needle task, ctx 256 to 4096, all variants |

E1 and E2 use random weights (speed and memory only depend on tensor shapes), so they can run before any training is done. E3 is the expensive one (~1 h per epoch per variant on a V100), so we'll spread the runs over our GPUs and run them overnight.

## Running everything (11/29)

Once GQA / MQA / Tucker are registered in `ATTENTION_BUILDERS`, one script runs E0-E3 for all variants on one machine from one commit:

```
SMOKE=1 bash scripts/run_all_experiments.sh   # ~10 min tiny version first, to check nothing crashes
bash scripts/run_all_experiments.sh           # the real thing, ~9-10 h on the laptop (in tmux, plugged in)
```

- E0 runs the tests first and stops if anything fails. `tests/test_attention_variants.py` runs the same checks on every registered variant (cache == full forward, generation with/without cache, cache size vs formula, gradients, dropout), so the new modules get checked as soon as they're added. If a builder uses different arg names than the ones in `CASES` there (e.g. `n_kv`), change them in the test.
- E1 / E2 interleave the variants (2 rounds) so laptop speed drift hits all of them the same way. Results go to `results/final_<host>/`.
- E3 trains one variant after another, equal-cache pairs first. It resumes after a crash and skips runs that already have a BLEU score (the MHA run is reused). Run names now include the lr, e.g. `runs/tucker_ranks8-32-32_lr0.002_seed11111_fused`.
- At the end it makes the figures plus `table_quality.{md,tex}` in `figures/final_<host>/` (`python -m project.plot_results` can redo them any time).

## Expected results

- **Cache / params:** measured cache sizes match the table above exactly (Tucker caches one latent K and V per token, shared by all heads).
- **Quality at equal cache:** Tucker roughly matches GQA / MQA with fewer parameters. The paper reports a small gap (val loss 2.61 -> 2.68 for an 8x smaller cache than GQA in its LLaMA-3 1B runs). We expect (8,16,16) to drop more noticeably, and head-mode compression (4,32,32) to cost a little extra.
- **Decode speed:** see the early results below. In MiniTorch, a smaller cache should only give a clear speedup at larger batch x context; at batch 1 the differences will be small.
- **Training speed:** Tucker has fewer weights but more small matmuls, so it may not train faster in MiniTorch. Worth reporting either way.
- **Long context (if E4):** small ranks lose retrieval accuracy faster as the context grows.

## Planned figures / tables

| | content | from |
|---|---|---|
| Table 1 | params, cache, val loss, BLEU for every variant | E3 + theory |
| Fig 1 | decode ms/token vs context length, one line per variant | E1 |
| Fig 2 | KV cache size: theory vs measured | E1 + theory |
| Fig 3 | KV cache speedup (no cache vs cache) vs context length | E1 |
| Fig 4 | val loss (or BLEU) vs cache size, all variants | E3 |
| Fig 5 | training tokens/s vs sequence length | E2 |
| Fig 6 | retrieval accuracy vs context length per rank | E4 (optional) |

## Early results: KV cache for MHA

MHA with the new KV cache, RTX 5070 Ti laptop GPU (WSL2, CUDA 12.8), random weights, `results/decode_laptop.csv`:

| setting | without cache | with KV cache | speedup |
|---|---:|---:|---:|
| batch 1, ctx 2048 | 4284 ms/token | 315 ms/token | 13.6x |
| batch 8, ctx 1024 | 9685 ms/token | 369 ms/token | 26x |

Finding that matters for E1: a decode step has a ~270 ms fixed cost, because every MiniTorch op allocates GPU memory and copies data both ways. The part that grows with context is small at batch 1 (280 -> 315 ms going from ctx 64 to 2048) and larger at batch 8 (275 -> 369 ms from ctx 64 to 1024). So Tucker's smaller cache should show up in decode time mostly at large batch x context, which is why E1 includes batch 8 and 16.

Two fixes to shared code that came out of this (both on the `kv-cache` branch):
- `minitorch/cuda_kernel_ops.py`: use the GPU's primary context instead of `pycuda.autoinit`. With autoinit, torch and pycuda end up in different CUDA contexts and the softmax kernel tests crash with "invalid argument" on WSL2 + RTX 50xx.
- `minitorch/nn.py`: `one_hot` no longer builds `np.eye(vocab)` on every call. That alone was ~80 ms per decode step (357 -> 269 ms), and it speeds up training too. Outputs are unchanged.

## Plugging in a new attention variant

So GQA / MQA / Tucker work with the KV cache and the benchmark script, the module needs:

- `forward(x)`: same as `MultiHeadAttention.forward`, x is (batch, seq, n_embd)
- `init_cache(layer_cache)`: allocate what it caches with `layer_cache.alloc(name, shape, seq_axis)`
- `step(x, layer_cache)`: attention for only the new tokens; write the new K/V with `layer_cache.write`, read the full history with `layer_cache.read`

`MultiHeadAttention.step` in `minitorch/modules_transfomer.py` is a working example. Then add a builder to `ATTENTION_BUILDERS` in `project/benchmark.py`. For Tucker, the cache holds `K = X U3` and `V = X U3~` (batch x seq x r3, shared by all heads) instead of per-head K/V.

### Tests for Tucker

- `project/tucker_reference.py`: plain numpy Tucker attention written straight from the paper's equations, plus exact conversions from MHA / GQA / MQA weights into Tucker factors.
- `tests/test_tucker_reference.py`: checks the reference itself, including the paper's claim that MHA / GQA / MQA are Tucker with ranks (H, d, n_kv*d_h). It matches to ~1e-10, which could also go in the report as a validation step.
- `tests/test_tucker_attention.py`: tests for the MiniTorch module (skipped until `minitorch.TuckerAttention` exists): forward vs the reference, full-rank Tucker loaded from MHA weights == `MultiHeadAttention`, `step()` == forward, cache size and param count, backward, and generation with / without cache. The docstring at the top lists what it assumes about the module (constructor args and a `load_tucker_factors(dict)` method so the tests can set known weights). Easy to adapt if the names end up different.

## Open questions

- Are the Tucker ranks above OK? Bias terms in Tucker or not?
- Where's the BLEU eval code from the midterm? It needs to be in the repo so all variants are scored the same way.
- Do we want to do E4? MiniTorch is too slow to train on long sequences (~1 h per epoch even at length 40), so E4 would be a small side experiment in PyTorch, clearly labeled as such in the report. Everything else stays in MiniTorch.
