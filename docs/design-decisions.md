# Design decisions

- Start with a tiny random model and independent explicit-attention oracle. It is
  fast to test and exposes masks/positions without downloads. GPT-2 is next,
  requiring a separate model implementation; the tiny architecture is not GPT-2.
- Use FP32 CPU as the correctness anchor. Detect MPS but defer its support to
  avoid creating a second optimization project before NVIDIA work is possible.
- Use SDPA and library GEMM initially. Full-prefix generation is intentionally
  uncached so a cache optimization has a clear numerical/performance comparator.
- Keep model math separate from request orchestration. No fake concurrency loop
  or allocator without real K/V data is presented as completed functionality.
- CMake builds a real C++ CPU reference; future CUDA dispatch uses the owner's
  preferred PyTorch custom operators. Python does not currently call the C++ code.
- Keep CUDA architectures configurable/detected by PyTorch on the target machine.
- Initial capacity 256 keeps tests cheap. 8K is a future tested engine target;
  GPT-2 checkpoint position limits remain authoritative.
- Unit tests run offline. Automatic model downloads are authorized for selected
  future checkpoint tests; versions/revisions and provenance must be recorded.
