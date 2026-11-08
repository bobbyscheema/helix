"""Reproducible uncached batch-one measurements; no serving or cache claims."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import statistics
import time
import torch
from helix import ModelConfig, TinyTransformer, TorchExecutor
from helix.hardware import inspect_hardware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--prompt-tokens', type=int, default=32)
    parser.add_argument('--output-tokens', type=int, default=16)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if min(args.prompt_tokens, args.output_tokens, args.runs, args.threads) < 1 or args.warmup < 0:
        parser.error('lengths, runs and threads must be positive; warmup must be nonnegative')
    torch.set_num_threads(args.threads)
    config = ModelConfig()
    if args.prompt_tokens + args.output_tokens > config.max_seq_len:
        parser.error('prompt plus output exceeds context capacity')
    executor = TorchExecutor(TinyTransformer.deterministic(config), args.device)
    prompt = (torch.arange(args.prompt_tokens, device=executor.device) % config.vocab_size).unsqueeze(0)

    def synchronize():
        if executor.device.type == 'cuda':
            torch.cuda.synchronize(executor.device)

    @torch.inference_mode()
    def run():
        tokens = prompt.clone()
        steps = []
        synchronize()
        start = time.perf_counter()
        previous = start
        for _ in range(args.output_tokens):
            next_token = executor.logits(tokens)[:, -1].argmax(-1, keepdim=True)
            tokens = torch.cat((tokens, next_token), dim=1)
            synchronize()
            now = time.perf_counter()
            steps.append((now - previous) * 1000)
            previous = now
        return (now - start) * 1000, steps

    for _ in range(args.warmup):
        run()
    if executor.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(executor.device)
    measurements = [run() for _ in range(args.runs)]
    latencies = sorted(total for total, _ in measurements)
    def percentile(p):
        # Nearest-rank sample quantile (small runs are illustrative only).
        import math
        return latencies[max(0, math.ceil(p * len(latencies)) - 1)]
    subsequent = [step for _, steps in measurements for step in steps[1:]]
    print(json.dumps({'kind': 'uncached_single_request',
        'recorded_at': datetime.now(timezone.utc).isoformat(), 'hardware': inspect_hardware(),
        'config': asdict(config), 'arguments': vars(args),
        'request_latency_ms_p50': percentile(.5), 'request_latency_ms_p95': percentile(.95),
        'first_token_ms_median': statistics.median(steps[0] for _, steps in measurements),
        'subsequent_token_ms_median': statistics.median(subsequent) if subsequent else None,
        'output_tokens_per_second': args.output_tokens * args.runs / (sum(latencies) / 1000),
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(executor.device)
            if executor.device.type == 'cuda' else None}, indent=2))


if __name__ == '__main__':
    main()
