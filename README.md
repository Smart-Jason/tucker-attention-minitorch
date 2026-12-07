# Tucker Approximate Attention Implementation and Evaluation for Long-Context Scaling

11-868 LLM Systems, Fall 2026 course project.
Jiesen Long, Soumil Gupta, Lucas Qin

We implemented Tucker attention in MiniTorch (the framework from the course assignments), together
with GQA/MQA, MLA, RoPE and a KV cache for incremental decoding, and compared them with standard
multi-head attention on cache size, translation quality, decoding / training speed and long-context
retrieval. Details and results are in the final report.

## What's in each folder

| Folder | Contents |
|---|---|
| `minitorch/` | The MiniTorch library from the assignments plus our additions: KV cache (`kv_cache.py`), cached generation (`generation.py`), attention variants (`modules_gqa.py`, `modules_tucker.py`, `modules_mla.py`), RoPE (`rope.py`). `cuda_kernels/` holds the compiled kernels. |
| `src/` | CUDA source: the assignment kernels (matmul, softmax, layer norm) and our latent RoPE and fused Tucker decoding kernels. |
| `project/` | Scripts for the experiments: benchmarks, IWSLT14 training and evaluation, MQAR and TinyStories / retrieval experiments, decode profiling, plotting, and a NumPy reference of Tucker attention. |
| `tests/` | Unit tests (KV cache, every attention variant, Tucker vs. the NumPy reference, MLA, RoPE, optimizer), plus the original assignment tests. |
| `kernel_tests/` | Tests for the fused softmax and layer norm kernels (from the assignment). |
| `results/` | Raw benchmark numbers (CSV) used in the report. |
| `runs/` | Logs and summaries of the IWSLT14 training runs (metrics per epoch, BLEU, generations). Checkpoints are not included. |
| `scripts/` | Shell scripts we used to set up GPU machines and run the experiment batches. |
| `docs/` | Our experiment plan from the middle of the project. |
| `logs/` | Kernel test logs from the assignment. |
