# Benchmarking

## Reproduce the uncached baseline

```sh
source .venv/bin/activate
python benchmarks/latency/baseline.py --device cpu --prompt-tokens 32 \
  --output-tokens 16 --warmup 3 --runs 10 --threads 1
```

The JSON includes model dimensions, command arguments, environment, CPU thread
count, timestamp, p50/p95 generation latency, first-token latency, median
subsequent-token interval, and aggregate output tokens per measured second.
Percentiles use nearest rank. Ten runs are a smoke baseline, not a statistically
strong latency distribution. Initialization, tokenization, warmup and hardware
inspection are outside timing. Timed work includes model execution, argmax and
token concatenation. Tokens are synthetic; exactly the requested number is
produced, without EOS stopping. Batch and concurrency are one. There is no
queueing, networking, cache, or scheduler in these measurements.

The first token measures prompt forward plus argmax/append. Later intervals
include full-prefix recomputation; they are not cached decode timings. SDPA is
a library primitive that may select optimized kernels; this baseline is naive
in its repeated full-prefix execution, not a claim of naive attention kernels.
CUDA runs synchronize each token so timings include completed device work.
That synchronization affects achievable throughput and must be retained for
like-for-like comparisons. CUDA peak allocated memory includes weights and
activations, but not all driver/reserved memory. CPU memory footprint is not yet
measured; vm_stat in the hardware report describes the entire machine.

## Recorded CPU observation

The checked-in [raw result](../benchmarks/latency/cpu-baseline.json) records an
Apple M4 Pro, 24 GiB RAM, macOS 15.6, Python 3.13.5, PyTorch 2.15.0, FP32,
2 layers / width 64, prompt 32, output 16, one CPU thread, 3 warmups, 10 runs:

| Metric | Observed |
| --- | ---: |
| Generation latency p50 | 4.350 ms |
| Generation latency p95 | 4.419 ms |
| First-token median | 0.257 ms |
| Subsequent-token interval median | 0.272 ms |
| Output tokens/second | 3,672.6 |

These are tiny random-model CPU numbers on this machine, subject to background
load and power state. They do not predict pretrained model throughput or CUDA
performance. No optimized-vs-baseline speedup has been established.

## Validation and future comparisons

Observed: `python -m pytest -q`: 36 passed, 1 CUDA test skipped. CMake Release
build plus CTest: 1 passed. CLI and Python example both generated token IDs.
[Environment snapshot](environment.json) captures tools and memory statistics.
`requirements-dev.lock` records the observed macOS dependency versions; it is not
a Linux CUDA lock. Install a suitable CUDA-enabled PyTorch on the remote target.

For each future optimization, hold weights, tokens, output budget, precision,
thread settings, batch/concurrency and device fixed. First establish logit/token
parity, then compare warmed repeated measurements. Separate prefill from cached
decode once the cache exists. Record arrival traces and completed output tokens
for scheduler comparisons. Report queue time, TTFT, ITL, request p50/p95/p99,
throughput, allocated/reserved GPU memory and cache occupancy. Use Nsight Systems
for launches/streams and Nsight Compute for bandwidth/utilization when installed;
run Compute Sanitizer on custom kernels. No NVIDIA GPU or remote GPU is currently
available, so CUDA compilation, kernel correctness, sanitizer and profiling
results remain untested. Never substitute MPS results for NVIDIA measurements.
