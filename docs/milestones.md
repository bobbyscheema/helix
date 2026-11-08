# Milestone checklist

## Phase 0 — foundation
- [x] Inspect repository, OS, hardware, compiler and Python/CUDA availability.
- [x] Initialize Git; isolated Python environment; MIT license.
- [x] Document architecture, invariants, choices and supported model scope.
- [x] Python packaging, pytest, CMake/CTest and C++17 CPU RMSNorm reference.
- [x] Portable hardware inspection command.

## Phase 1 — functional baseline
- [x] Tiny deterministic decoder: causal attention, RMSNorm, RoPE, SwiGLU.
- [x] Independent FP32 numerical oracle and causal/batch tests.
- [x] Explicit executor API, CPU default and unavailable-CUDA error.
- [x] Greedy generation, EOS, capacity checks and CLI/Python examples.
- [x] Reproducible full-prefix latency benchmark, no speedup claims.
- [ ] GPT-2 adapter, tokenizer and pretrained checkpoint numerical parity.
- [ ] Downloadable tiny GPT-2 integration test with pinned checkpoint revision.

## Original CUDA operator milestone — deferred until NVIDIA access
- [ ] PyTorch custom operator integration, CPU dispatch and custom CUDA RMSNorm.
- [ ] FP32/FP16/BF16 correctness and unsupported-layout/device checks.
- [ ] CUDA sanitizer, event timings and operator baseline comparison.

## Phase 3 — KV cache
- [ ] Contiguous preallocated K/V and incremental position/mask correctness.
- [ ] Paged tensors, per-request ownership, atomic allocation/rollback and safe reuse.
- [ ] OOM, growth, release, block-boundary and long-context stress tests.

## Phase 4 — concurrency
- [ ] Waiting/prefill/decode/completed/cancelled/failed transitions.
- [ ] Token/cache admission budgets, continuous batching and fair progress.
- [ ] Arrival during decode, EOS, cancellation, OOM cleanup and independent results.

## Phase 5 — paged attention
- [ ] Block-table gather reference; context and reuse parity.
- [ ] Actual CUDA paged decode attention and bandwidth/latency benchmarks.

## Phase 6 — serving
- [ ] Separate Python/FastAPI layer with IDs, streaming, cancellation and timeouts.
- [ ] Load generator; queue, TTFT, ITL, p50/p95/p99, throughput and memory metrics.

## Phase 7 — measured optimization
- [ ] Profile prefill/decode; record hardware/software and baseline workload.
- [ ] Select and measure chunked prefill/fusion/graphs against equivalent outputs.
- [ ] Demonstrate reproducible improvements; retain regression coverage.

Original owner choices: learning GPU systems; GPT-2; no remote GPU yet; correctness first;
8K future context goal; under 1B parameters; automatic downloads allowed;
PyTorch custom operators; Python plus optional FastAPI; MIT.


## Phase 2 revision — real model inference on Apple Silicon

The current request prioritizes Qwen2.5-0.5B-Instruct and MPS over GPT-2/CUDA.

- [x] Inspect prior implementation and local MPS availability.
- [x] Own Qwen2 GQA, half-split RoPE, biased QKV, RMSNorm, SwiGLU and tied head.
- [x] Strict safetensors loading, meta construction, pinned revision and real tokenizer.
- [x] CPU and MPS execution with explicit dtype/unsupported-operator policy.
- [x] Preallocated contiguous KV with positions, chunk masks, ownership and rollback.
- [x] Cached greedy decode, multiple EOS IDs, cleanup and uncached comparison path.
- [x] Interactive chat with history, UTF-8 streaming, /reset and /exit.
- [x] TTFT, total/decode throughput, KV bytes and explicitly labeled memory counters.
- [x] Offline small-model parity/cache tests and opt-in full-checkpoint reference tests.
- [x] MPS cached/uncached fixed-workload benchmark with identical output tokens.
- [x] Limitations and reproducible validation/benchmark commands.
- [ ] Continuous request scheduler and optional FastAPI serving.
- [ ] Paged allocation/attention, persistent prefix reuse, and custom accelerator kernels.
- [ ] NVIDIA hardware validation; no CUDA kernel or CUDA speedup claim.
