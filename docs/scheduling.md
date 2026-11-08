# Scheduling

Current generation is synchronous and single-request. Equal-length tensor
batches in forward() are not continuous batching.

The planned scheduler owns waiting → prefill → decode → completed transitions,
with terminal cancelled/failed states. It admits work only when both token and
KV block budgets fit. Each step snapshots work, executes it, commits generated
tokens, handles EOS/output bounds, then releases completed ownership. Arrivals
can join the next step while other requests remain active.

Cancellation must prevent future emissions and defer physical block reuse until
in-flight work completes. Timeout is a request deadline, not a promise that a
running GPU kernel can be interrupted. FIFO is the initial policy; compare
latency/memory-aware policies using identical arrival traces. Test no starvation,
independent sequence results, arrivals mid-decode, exhaustion and cleanup.
Chunked prefill and preemption follow basic continuous-batch correctness.
