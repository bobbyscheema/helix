"""Single-request greedy generation, optional explicit KV state and measurements."""
from dataclasses import dataclass, field
import time
from typing import Literal, Sequence
import torch
from helix.engine.executor import Executor
from helix.engine.runtime import memory_snapshot, synchronize


@dataclass(frozen=True)
class GenerationMetrics:
    elapsed_seconds: float
    time_to_first_token_seconds: float | None
    output_tokens_per_second: float
    decode_tokens_per_second: float | None
    cache_bytes: int
    memory: dict[str, int]


@dataclass(frozen=True)
class GenerationResult:
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    finish_reason: Literal['eos', 'length']
    metrics: GenerationMetrics | None = field(default=None, compare=False)


@torch.inference_mode()
def generate(executor: Executor, prompt: Sequence[int], max_new_tokens=16, eos_token_id=None,
             *, use_cache=None, on_token=None):
    prompt = tuple(prompt)
    if not prompt or any(type(t) is not int or not 0 <= t < executor.config.vocab_size for t in prompt):
        raise ValueError('prompt must contain valid integer token IDs')
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError('max_new_tokens must be a nonnegative integer')
    if eos_token_id is None:
        eos_ids = ()
    elif type(eos_token_id) is int:
        eos_ids = (eos_token_id,)
    elif isinstance(eos_token_id, (list, tuple, set, frozenset)):
        eos_ids = tuple(eos_token_id)
    else:
        raise ValueError('invalid EOS token ID')
    if any(type(t) is not int or not 0 <= t < executor.config.vocab_size for t in eos_ids):
        raise ValueError('invalid EOS token ID')
    if len(prompt) + max_new_tokens > executor.config.max_seq_len:
        raise ValueError('prompt plus output budget exceeds model context limit')
    use_cache = executor.supports_cache if use_cache is None else use_cache
    if use_cache and not executor.supports_cache:
        raise ValueError('this model does not support KV caching')
    synchronize(executor.device)
    start = time.perf_counter()
    first = last = None
    output, reason = [], 'length'
    cache = None
    cache_bytes = 0
    try:
        if use_cache and max_new_tokens:
            cache = executor.create_cache(len(prompt) + max_new_tokens)
            cache_bytes = cache.nbytes
        tokens = torch.tensor([prompt], dtype=torch.long, device=executor.device)
        for _ in range(max_new_tokens):
            next_id = int(executor.next_logits(tokens, cache)[0].argmax().item())
            # item() waits for the chosen token on MPS/CUDA before timestamping it.
            last = time.perf_counter()
            if first is None:
                first = last
            output.append(next_id)
            if on_token is not None:
                on_token(next_id)
            if next_id in eos_ids:
                reason = 'eos'
                break
            next_tensor = tokens.new_tensor([[next_id]])
            tokens = next_tensor if cache is not None else torch.cat((tokens, next_tensor), dim=1)
        synchronize(executor.device)
        elapsed = time.perf_counter() - start
        memory = memory_snapshot(executor.device)
    finally:
        if cache is not None:
            cache.close()
    decode_rate = (len(output) - 1) / (last - first) if len(output) > 1 and last > first else None
    metrics = GenerationMetrics(elapsed, first - start if first is not None else None,
        len(output) / elapsed if elapsed else 0., decode_rate, cache_bytes, memory)
    return GenerationResult(prompt, tuple(output), reason, metrics)
