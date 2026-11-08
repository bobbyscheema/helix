# Phase 2: pretrained inference on Apple Silicon

## What changed

Phase 1 supplied a random-weight FP32 CPU tiny decoder and uncached generation.
This phase adds an independently implemented Qwen2 dense decoder, pinned real
weights/tokenizer, MPS execution, a bounded contiguous KV cache, cached greedy
decoding, interactive terminal chat and measured performance. No external
model's forward/generate is used in HELIX inference. Transformers models are
loaded only inside tests and the explicit validation script.

## Quick start

```sh
source .venv/bin/activate
python -m pip install -e '.[test,pretrained]'
helix-chat --device mps
helix-chat --device mps --prompt 'What is the capital of France? Answer in one sentence.'
helix-chat --device cpu --dtype float32 --prompt 'What is 2 + 2?'
```

The observed MPS answer to the first one-shot prompt is: “The capital of France
is Paris.” Model quality is limited by the 0.5B checkpoint: fluent responses can
still be factually wrong. The project verifies numerical execution, not factual
reliability or general reasoning quality.

Use `/reset` to discard conversation history and `/exit` to leave. Ctrl-C during
a response closes its cache and keeps history through the previous completed
turn. EOF exits. History is templated using the actual tokenizer, with a system
message and assistant-generation prefix. Within a turn, prompt prefill runs once
and all subsequent model calls receive a single token. Each new turn re-prefills
its complete history; persistent cross-turn prefix caches are not implemented.

`--max-new-tokens` defaults to 128. `--context-limit` defaults to 8192 including
output budget, bounded by checkpoint capacity (32768). Input is rejected before
execution when its full budget cannot fit. No silent truncation, context
extension or long-context quality claim is made. Performance tests use short
prompts; 8K/32K prefill performance and memory high-water marks are not validated.
`--no-cache` preserves the full-prefix comparison path. `--local-files-only`
requires cached assets; `--model /path/to/snapshot` loads local files.

## Backend contract

MPS availability is checked before loading. MPS defaults to FP16 and CPU to FP32;
`--dtype float32` selects the reference precision on MPS as well. BF16,
quantization and FP64 are not supported by this interface. The checkpoint's
BF16 weights convert exactly to FP16/FP32 representable values; activation math
at those precisions can differ. RMSNorm reduction and RoPE angles use FP32.

Device policy is implemented outside model code. `auto` chooses CUDA if present,
then MPS, then CPU. Explicit unavailable devices fail. Unsupported MPS operators
raise an actionable error to retry with `--device cpu --dtype float32`; model
state is not silently migrated mid-request. `PYTORCH_ENABLE_MPS_FALLBACK=1` is
rejected to prevent invisible mixed CPU/GPU execution. Unset it when using MPS.
Backend APIs follow the [PyTorch MPS documentation](https://docs.pytorch.org/docs/2.15/notes/mps.html).

CUDA selection is a future-compatible tensor path, not a validated NVIDIA
backend. No CUDA kernels, CUDA sanitizer checks or CUDA performance results
were produced on this machine. No custom Metal kernel is claimed either.

## Correctness and trusted reference

The installed development environment is Python 3.13.5, PyTorch 2.15.0,
Transformers 4.57.6 on macOS 15.6 / M4 Pro, 24 GiB unified RAM. Ordinary tests
are offline and instantiate small Qwen2 models with fixed seeds. They load the
same weights into HELIX and Transformers and compare full logits against eager
attention at FP32 (rtol=1e-4, atol=2e-6), including GQA and RoPE. MPS small-model
tests cover FP32/FP16, caching and token equality. Cache tests cover chunk masks,
capacity boundaries, incomplete/failed publication, stable allocation, model
ownership, reset/reuse, interleaved requests and cleanup on consumer errors.

Full checkpoint validation is explicit and offline after the initial download:

```sh
HELIX_TEST_PRETRAINED=1 python -m pytest -q tests/integration/test_pretrained_qwen.py
python scripts/validate_qwen.py --device cpu --dtype float32
python scripts/validate_qwen.py --device mps --dtype float16
```

Checkpoint revision: `7ae557604adf67be50417f59c2c2f167def9a775`. Full-model CPU
FP32 compares all prompt logits to Transformers eager attention (rtol=2e-4,
atol=2e-4). Full-model MPS FP16 compares all prompt logits to Transformers FP16
MPS SDPA (rtol=1e-3, atol=1e-3). Greedy loops in the reference explicitly call
its forward with past_key_values; no reference model.generate() is needed.
Tests additionally require cached and uncached token identity for their fixtures.
Final local run with `HELIX_TEST_PRETRAINED=1 python -m pytest -q`: **65 passed,
1 skipped** (the NVIDIA CUDA test). CTest: **1 passed**. The validation script
also confirmed cached/uncached/reference token identity on all three prompts,
including Chinese, on CPU FP32 and MPS FP16. CPU maximum prompt-logit error was
at most 0.000171 across those prompts; MPS same-dtype prompt logits matched
exactly for the recorded fixtures. Reports from the runnable script are checked in as
[CPU validation](../benchmarks/pretrained/validation-cpu-fp32.json) and
[MPS validation](../benchmarks/pretrained/validation-mps-fp16.json).

FP16 is not numerically identical to FP32. A diagnostic English prompt showed
maximum all-position logit difference ~0.400, mean ~0.0141, and final-position
maximum ~0.0358 for FP16 MPS versus FP32 CPU. Its same-dtype MPS/SDPA comparison
was exact. These observations are not universal error bounds. Near-tied logits
may yield different greedy tokens between precisions/backends or cached/full
shapes on other prompts; exact token agreement is established only for tested
fixtures, not all possible conversations. To compare a same-dtype HF reference,
load it with `from_pretrained(dtype=...)` before device transfer: casting an
already constructed FP32 model to FP16 also truncates its RoPE frequency buffer
and changes the intended reference. No tolerances were relaxed to hide that
reference-construction issue.

## Performance and memory

Run `python benchmarks/pretrained/benchmark.py --device mps --local-files-only`.
The harness checks output-token identity across every cached/uncached measured
run before reporting speedup. The saved run uses one warmup per path, three
measured runs, four CPU threads, a 48-token templated prompt, and a fixed 64-token
output. EOS is disabled in this mechanical workload to hold output length fixed;
chat uses the checkpoint EOS IDs normally. Loading, downloads and tokenization
are excluded; cache allocation, model execution and greedy selection are included.

| Same-machine execution | Uncached output tok/s | Cached output tok/s | Total-time speedup |
| --- | ---: | ---: | ---: |
| MPS FP16 | 36.2 | 99.7 | 2.75x |
| CPU FP32 | 13.6 | 56.7 | 4.16x |

MPS median TTFT was 21.8 ms uncached and 22.0 ms cached; median cached decode
rate was 101.6 tok/s. Cache improves repeated decoding, not initial prefill.
Raw samples, output token IDs, model configuration and environment are in
[MPS benchmark](../benchmarks/pretrained/mps-fp16.json) and
[CPU benchmark](../benchmarks/pretrained/cpu-fp32.json). Three runs are an initial
observation, not a statistically strong service-level latency distribution.
These within-backend cache speedups do not isolate MPS versus CPU device speed,
since their precisions differ. Background load, thermal state, prompt shape and
output length affect results. No concurrency throughput claim is made.

For the saved MPS cached workload, the cache reserves 1.3125 MiB. Device tensor
allocation at generation end was ~961.4 MiB, driver allocation ~1050.7 MiB, and
process lifetime peak RSS ~2.19 GiB. Memory is sampled with KV still live.
Driver/tensor values are snapshots, not measured peaks. Process peak includes
loading; unified memory counters overlap and must not be added. See
[memory management](memory-management.md) for accounting and lifetime details.
TTFT measures the first selected token ready on device/host, before callback
printing; it excludes loading/tokenization/queueing. Total time includes callback
work if enabled; the benchmark has no callbacks. Decode tok/s excludes first
prefill/token time. Stop token IDs count as generated tokens.

## Remaining limits

- Single-request synchronous generation; no continuous batching, scheduler, HTTP
  server, timeout manager or thread-safe model/cache mutation.
- Contiguous allocation only; no paging, prefix sharing, dynamic cache growth or
  cross-turn KV reuse. Capacity reservation can over-allocate for early EOS.
- Equal-length unpadded forward batches only; no heterogeneous padded batches.
- GQA expands KV heads temporarily for SDPA. This adds allocations/bandwidth.
- Only dense full-attention Qwen2 with ordinary RoPE and SiLU is implemented;
  other families, sliding window/scaled RoPE, MoE and multimodal inputs fail or
  are outside tested support. Only the selected 0.5B checkpoint is qualified.
- Greedy decoding only, without checkpoint sampling/repetition penalties.
- No custom accelerator kernels, quantization, speculative decoding, graph
  capture or distributed execution. Performance work should follow profiling.
- CPU RSS is a process peak, MPS memory snapshots are not peak device usage, and
  no 8K/32K or sustained-concurrency performance claim is made.
