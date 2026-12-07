"""
Greedy generation with and without the KV cache.

generate_with_cache    : prefill the prompt once, then feed one token per step
generate_without_cache : rerun the full forward on the whole sequence every step
                         (what you get with no cache; used as the baseline)
"""
import time
from typing import Dict, List

import numpy as np

from .kv_cache import inference_mode
from .tensor_functions import tensor_from_numpy


def _ids(arr: np.ndarray, backend):
    return tensor_from_numpy(np.ascontiguousarray(arr, dtype=np.float32), backend=backend)


def _last_token_argmax(logits) -> np.ndarray:
    # logits: (batch, seq, vocab) -> (batch,)
    return logits.to_numpy()[:, -1, :].argmax(axis=-1)


def generate_with_cache(model, prompt: np.ndarray, max_new_tokens: int, max_len: int = None,
                        return_timing: bool = False):
    """prompt: int array (batch, prompt_len). Returns (batch, prompt_len + max_new_tokens)."""
    batch_size, prompt_len = prompt.shape
    if max_len is None:
        max_len = prompt_len + max_new_tokens
    backend = model.backend
    tokens: List[np.ndarray] = [prompt]
    timing: Dict[str, object] = {"prefill_s": 0.0, "decode_s": []}

    with inference_mode(model):
        cache = model.init_cache(batch_size, max_len)

        t0 = time.perf_counter()
        logits = model.step(_ids(prompt, backend), cache)
        timing["prefill_s"] = time.perf_counter() - t0
        next_tok = _last_token_argmax(logits)
        tokens.append(next_tok[:, None])

        # the prefill already produced the first new token
        for _ in range(max_new_tokens - 1):
            t0 = time.perf_counter()
            logits = model.step(_ids(next_tok[:, None], backend), cache)
            timing["decode_s"].append(time.perf_counter() - t0)
            next_tok = _last_token_argmax(logits)
            tokens.append(next_tok[:, None])

    out = np.concatenate(tokens, axis=1).astype(np.int64)
    if return_timing:
        timing["cache_bytes"] = cache.used_bytes()
        return out, timing
    return out


def generate_without_cache(model, prompt: np.ndarray, max_new_tokens: int,
                           return_timing: bool = False):
    """Baseline: recompute attention over the whole prefix for every new token."""
    backend = model.backend
    seq = prompt.copy()
    step_times = []

    with inference_mode(model):
        for _ in range(max_new_tokens):
            t0 = time.perf_counter()
            logits = model(idx=_ids(seq, backend))
            step_times.append(time.perf_counter() - t0)
            next_tok = _last_token_argmax(logits)
            seq = np.concatenate([seq, next_tok[:, None]], axis=1)

    seq = seq.astype(np.int64)
    if return_timing:
        return seq, {"step_s": step_times}
    return seq
