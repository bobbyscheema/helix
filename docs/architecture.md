# HELIX architecture

## Scope and status

HELIX is a learning-focused inference engine implemented directly on foundational
PyTorch/C++/CUDA libraries. Phase 0 and the tiny-model portion of Phase 1 run
locally. No third-party inference server is involved. There is no production
readiness claim. The first pretrained target is GPT-2, under 1B parameters.
An 8K context is a future engine capacity goal, not a supported GPT-2 feature.

## Data flow

Current: token IDs → greedy generation → Executor.logits → tiny transformer → logits.

Planned: Python/FastAPI request → scheduler → prefill/decode work plan → executor
→ operators and model weights → contiguous/paged KV storage. Completion events
return to the scheduler, which owns request state and releases resources.
Serving only translates requests/events; it never owns cache blocks or runs
model math. C++ will own the performance-sensitive runtime, allocator, and
scheduler as profiling and stable interfaces justify migrations.

## Component contracts

| Component | Public API | Responsibility and invariant |
| --- | --- | --- |
| ModelConfig | immutable validated dataclass | Positive dimensions, even integral head width, finite positive epsilon/theta |
| TinyTransformer | deterministic(config, seed), forward(ids) | Nonempty int64 [B,T], T within capacity; FP32 [B,T,V] logits; causal attention |
| TorchExecutor | logits(ids), config, device | Own model placement and evaluation/inference mode; explicit CPU/CUDA selection; FP32 only |
| Generation | generate(executor, prompt, budget, eos) | One request; immutable result; validate capacity before execution; EOS included in output |
| ByteTokenizer | encode(text), decode(ids) | UTF-8 bytes + 3, BOS=1, EOS=2; 0 reserved; generated invalid UTF-8 decodes with replacement |
| Independent oracle | forward_reference(model, ids) | FP32 explicit causal softmax and pairwise RoPE; same weights, separately written math |
| Native CPU reference | helix::rmsnorm | FP32 contiguous rows, caller-owned buffers; double reduction; CTest; not yet bound to Python |
| Hardware report | inspect_hardware() | Report available tooling/devices without requiring NVIDIA tools |

Executor is a structural Python Protocol. Future cached execution will add
explicit prefill/decode methods and cache handles rather than smuggling state
into logits(). TorchExecutor currently takes ownership of model placement;
callers must not mutate or move that model while using the executor.

## Tiny architecture

Defaults: vocabulary 259, width 64, 2 layers, 4 heads (dimension 16), FFN width
128, capacity 256, RMS epsilon 1e-5, RoPE theta 10,000. There is no dropout,
bias, grouped-query attention, padding, or tied embedding/head weights.
Each layer computes x += attention(RMSNorm(x)), followed by
x += down(SiLU(gate(RMSNorm(x))) * up(RMSNorm(x))). Attention uses packed QKV,
adjacent-pair RoPE at absolute positions 0..T-1, scale 1/sqrt(head_dim), and
causal PyTorch SDPA with dropout explicitly zero. Final RMSNorm precedes the
language-model head. Initial weights are deterministic random weights, not
trained language weights. The CLI demonstrates inference mechanics, not useful text.

The implementation follows the [PyTorch SDPA contract](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html).
Seeds reproduce initialization within the tested environment; exact cross-version
or cross-device bit identity is not promised; see [PyTorch reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html).

## Model support

Only the tiny architecture above is implemented. GPT-2 needs its own adapter:
learned position embeddings, LayerNorm, biased projections, GELU FFN, compatible
weight transposes and tied head, plus the correct BPE tokenizer. Standard
[GPT-2 configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json)
has 1,024 positions. Raising a config integer to 8,192 does not extend a
pretrained learned position table or establish long-context quality. Select or
train an explicit extension before claiming 8K pretrained support. Downloads are
allowed by the project owner; keep ordinary unit tests offline and put model
integration downloads in a separately selectable test path.

## Correctness and resource assumptions

No KV cache, scheduler, streaming, sampling, or HTTP server exists yet. Batched
forward accepts equal-length unpadded sequences; generation accepts one sequence.
Full-prefix recomputation is deliberate. Prompt plus maximum output must fit
capacity; zero output is valid. An EOS already in the prompt does not terminate
generation. Lowest token ID wins argmax ties. There is no hidden device fallback:
requesting unavailable CUDA fails. MPS is detected but not an execution backend.
FP16/BF16 must wait for validated backend-specific tolerances.

Reference tests cover full logits, prefix causality, sequence independence,
normalization, RoPE, greedy tokens, EOS, bounds, and initialization RNG isolation.
FP32 CPU logit tolerance is rtol=1e-5, atol=2e-6. Optional GPU comparison uses
rtol=1e-4, atol=1e-5 and skips without NVIDIA hardware.

## GPU evolution

1. Add GPT-2 loading and independent checkpoint parity, preserving the tiny oracle.
2. Register RMSNorm CUDA through PyTorch custom operators, preserving CPU fallback;
   test zero/odd widths, strides, dtypes and sanitizer results on an actual GPU.
   GPT-2 uses LayerNorm, so RMSNorm is initially a tiny-model learning operator.
3. Add contiguous KV ownership and incremental RoPE positions; compare every step
   with full-prefix logits. Use PyTorch/cuBLAS GEMM rather than custom GEMM.
4. Implement transactional block allocation and real paged K/V tensor storage.
5. Introduce scheduler state transitions and continuous admission; execute real
   batches before claiming throughput improvements.
6. Add block-table-aware attention with an explicit gather fallback first, then
   a custom CUDA decode kernel and numerical/block-boundary tests.
7. Expose Python/FastAPI and measured queue/TTFT/inter-token metrics. Profile
   prefill and decode separately; only then select fusion, streams, or graphs.

Remote Linux NVIDIA hardware is required for CUDA compilation/runtime validation,
Compute Sanitizer, and Nsight. There is currently no remote GPU. Never label
CPU or Apple GPU measurements as CUDA results or infer a CUDA speedup from them.
