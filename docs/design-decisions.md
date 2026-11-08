# Design decisions

- Preserve the tiny random model and independent oracle for cheap deterministic
  tests. The selected real checkpoint is now Qwen2.5-0.5B-Instruct, superseding
  the original GPT-2 preference per the Phase 2 request.
- Implement Qwen2 model math ourselves with library tensor/SDPA/GEMM operations.
  Transformers is a tokenizer and test oracle, not the production model executor.
- Use FP16 MPS for Apple Silicon and FP32 CPU as the numerical anchor. Keep dtype
  and device selection explicit. Reject hidden MPS fallback and unsupported
  attention/RoPE configurations instead of silently changing model semantics.
- Use a pinned snapshot, safetensors and meta-device construction with strict
  state assignment. Keep the large tied vocabulary matrix physically shared.
- Use a request-owned preallocated contiguous cache first. Transactional length
  publication and cleanup come before paging or allocator complexity. Separate
  cached and uncached paths permit numerical and performance comparison.
- Use last-position vocabulary projection in generation to avoid unnecessarily
  large prompt-logit tensors. Full logits remain available for validation.
- Re-prefill chat history each turn; retain KV only within a turn. Persistent
  conversational prefix reuse needs a separate lifetime and invalidation design.
- Implement GQA with explicit KV-head expansion for portable SDPA compatibility.
  Optimize that traffic only after profiling. No custom Metal kernels are claimed.
- Separate device policy and explicit KV handles from orchestration so a future
  CUDA executor or scheduler can preserve generation/tokenizer interfaces.
- CMake retains the standalone C++17 CPU RMSNorm reference; Python does not call
  it. Future CUDA operators use PyTorch custom operator registration. No CUDA
  architecture is hardcoded and NVIDIA runtime validation remains pending.
- Keep normal tests offline. Full downloaded-model tests require an explicit
  environment flag and cached weights; automatic downloads remain authorized
  when the user launches pretrained chat or benchmarking.
