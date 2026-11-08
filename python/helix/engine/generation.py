"""Single-request greedy generation with full-prefix recomputation."""
from dataclasses import dataclass
from typing import Literal, Sequence
import torch
from helix.engine.executor import Executor


@dataclass(frozen=True)
class GenerationResult:
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    finish_reason: Literal['eos', 'length']


@torch.inference_mode()
def generate(executor: Executor, prompt: Sequence[int], max_new_tokens=16, eos_token_id=None):
    prompt = tuple(prompt)
    if not prompt or any(type(t) is not int or not 0 <= t < executor.config.vocab_size for t in prompt):
        raise ValueError('prompt must contain valid integer token IDs')
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError('max_new_tokens must be a nonnegative integer')
    if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < executor.config.vocab_size):
        raise ValueError('invalid EOS token ID')
    # Reserve capacity for the whole result, before performing any execution.
    if len(prompt) + max_new_tokens > executor.config.max_seq_len:
        raise ValueError('prompt plus output budget exceeds model context limit')
    tokens = torch.tensor([prompt], dtype=torch.long, device=executor.device)
    output = []
    for _ in range(max_new_tokens):
        next_id = int(executor.logits(tokens)[0, -1].argmax().item())
        output.append(next_id)
        if next_id == eos_token_id:
            return GenerationResult(prompt, tuple(output), 'eos')
        tokens = torch.cat((tokens, tokens.new_tensor([[next_id]])), dim=1)
    return GenerationResult(prompt, tuple(output), 'length')
