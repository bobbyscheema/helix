"""Full downloaded-weight numerical and greedy parity report (test oracle only)."""
import argparse
from datetime import datetime, timezone
import json
import torch
from transformers import Qwen2ForCausalLM
from helix import generate
from helix.models.pretrained import load_pretrained


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--dtype', choices=['float32', 'float16'], default='float32')
    args = parser.parse_args()
    torch.set_num_threads(4)
    dtype = getattr(torch, args.dtype)
    engine = load_pretrained(device=args.device, dtype=dtype, local_files_only=True)
    implementation = 'eager' if dtype == torch.float32 else 'sdpa'
    reference = Qwen2ForCausalLM.from_pretrained(engine.model_path, dtype=dtype,
        attn_implementation=implementation, local_files_only=True).to(args.device).eval()
    reports = []
    for question in ('What is the capital of France? Answer in one sentence.',
                     'What is 2 + 2? Answer briefly.', '用中文说你好。'):
        prompt = engine.encode_chat([{'role': 'system', 'content': 'You are a helpful assistant.'},
                                     {'role': 'user', 'content': question}])
        ids = torch.tensor([prompt], device=args.device)
        expected_logits = reference(ids, use_cache=False).logits.float().cpu()
        actual_logits = engine.executor.logits(ids).cpu()
        rtol, atol = (2e-4, 2e-4) if dtype == torch.float32 else (1e-3, 1e-3)
        torch.testing.assert_close(actual_logits, expected_logits, rtol=rtol, atol=atol)
        expected_tokens, past, current = [], None, ids
        for _ in range(24):
            result = reference(current, past_key_values=past, use_cache=True)
            past = result.past_key_values
            token = int(result.logits[0, -1].argmax().item())
            expected_tokens.append(token)
            if token in engine.eos_token_ids:
                break
            current = torch.tensor([[token]], device=args.device)
        cached = generate(engine.executor, prompt, 24, engine.eos_token_ids)
        uncached = generate(engine.executor, prompt, 24, engine.eos_token_ids, use_cache=False)
        if cached.output_token_ids != tuple(expected_tokens) or uncached.output_token_ids != tuple(expected_tokens):
            raise AssertionError(f'greedy parity failed for {question!r}')
        difference = (actual_logits - expected_logits).abs()
        reports.append({'prompt': question, 'prompt_tokens': len(prompt),
            'logit_max_abs_error': difference.max().item(),
            'logit_mean_abs_error': difference.mean().item(), 'rtol': rtol, 'atol': atol,
            'tokens_match_reference_and_uncached': True,
            'output_token_ids': cached.output_token_ids, 'text': engine.decode(cached.output_token_ids)})
    print(json.dumps({'recorded_at': datetime.now(timezone.utc).isoformat(),
        'revision': engine.revision, 'torch': torch.__version__, 'device': args.device,
        'dtype': args.dtype, 'reference': 'Transformers Qwen2ForCausalLM',
        'reference_attention': implementation, 'prompts': reports}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
