"""Compare HELIX cached and uncached execution on identical real-model token workloads."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import statistics
import torch
from helix import generate
from helix.hardware import inspect_hardware
from helix.models.pretrained import load_pretrained


PROMPT = ('Explain how a CPU and a GPU differ, and why caching previous attention keys '
          'and values helps a language model generate text. Give concrete examples.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='mps')
    parser.add_argument('--dtype', choices=['float32', 'float16'])
    parser.add_argument('--output-tokens', type=int, default=64)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prompt', default=PROMPT)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if min(args.output_tokens, args.runs, args.threads) <= 0 or args.warmup < 0:
        parser.error('output tokens, runs and threads must be positive; warmup nonnegative')
    torch.set_num_threads(args.threads)
    engine = load_pretrained(device=args.device, dtype=getattr(torch, args.dtype) if args.dtype else None,
                             local_files_only=args.local_files_only)
    prompt = engine.encode_chat([{'role': 'system', 'content': 'You are a helpful assistant.'},
                                 {'role': 'user', 'content': args.prompt}])
    cases = {}
    token_reference = None
    # Explicit fixed length: no EOS stopping. Hold all model/workload parameters fixed.
    for cached in (False, True):
        for _ in range(args.warmup):
            generate(engine.executor, prompt, args.output_tokens, use_cache=cached)
        samples = []
        for _ in range(args.runs):
            result = generate(engine.executor, prompt, args.output_tokens, use_cache=cached)
            if token_reference is None:
                token_reference = result.output_token_ids
            elif result.output_token_ids != token_reference:
                raise RuntimeError('cached/uncached or repeated-run token mismatch; refusing speedup comparison')
            samples.append(asdict(result.metrics))
        cases['cached' if cached else 'uncached'] = {
            'samples': samples,
            'median_elapsed_seconds': statistics.median(s['elapsed_seconds'] for s in samples),
            'median_ttft_seconds': statistics.median(s['time_to_first_token_seconds'] for s in samples),
            'median_output_tokens_per_second': statistics.median(s['output_tokens_per_second'] for s in samples),
            'median_decode_tokens_per_second': statistics.median(s['decode_tokens_per_second'] for s in samples)
                if args.output_tokens > 1 else None}
    print(json.dumps({'recorded_at': datetime.now(timezone.utc).isoformat(),
        'hardware': inspect_hardware(), 'arguments': vars(args), 'revision': engine.revision,
        'dtype': str(engine.executor.dtype), 'model_config': asdict(engine.executor.config),
        'prompt_token_count': len(prompt), 'output_token_ids': token_reference,
        'output_text': engine.decode(token_reference), 'cases': cases,
        'cached_speedup': cases['uncached']['median_elapsed_seconds'] / cases['cached']['median_elapsed_seconds'],
        'notes': 'Batch/concurrency=1; fixed token budget, EOS disabled; initialization/download/tokenization excluded; cache allocation included. MPS memory is an end-of-generation snapshot with live KV, not a measured device peak. Process RSS is lifetime high-water mark.'}, indent=2))


if __name__ == '__main__':
    main()
