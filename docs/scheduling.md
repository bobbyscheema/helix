# Scheduling

Current generation is synchronous and single-request, with explicit per-request
contiguous KV state. Qwen model forward supports equal-length unpadded batches;
that is not continuous batching. Chat re-prefills history per turn and caches
within a turn. CLI interruption closes request KV storage; no asynchronous
cancellation, timeout, HTTP server or concurrent request manager exists yet.
Interleaved model calls with independent caches are tested, but simultaneous
threads/streams are not a supported execution contract.

The planned scheduler owns waiting → prefill → decode → completed transitions,
with terminal cancelled/failed states. It admits work only when both token and
KV budgets fit. Each step snapshots work, executes it, commits generated tokens,
handles EOS/output bounds, then releases ownership. Arrivals can join the next
step while existing requests remain active. Explicit executor/cache handles
preserve this separation from model loading and backend device selection.

Cancellation must prevent future emissions and defer physical block reuse until
in-flight work completes. A timeout is a deadline, not an interruptible GPU kernel.
FIFO comes first; compare policies on identical arrival traces. Test starvation,
independent sequences, arrival mid-decode, exhaustion and cleanup before adding
chunked prefill or preemption.
