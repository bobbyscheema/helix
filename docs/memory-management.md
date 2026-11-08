# Memory management

## Current contiguous request cache

Qwen generation allocates one contiguous tensor with shape
[layers, 2, batch, KV-heads, capacity, head-dimension], on the model device and
with the model dtype. Capacity equals prompt + maximum requested output.
Demand is `2 * layers * batch * KV-heads * capacity * head-dim * element-bytes`.
For Qwen0.5B FP16, that is 12,288 bytes per reserved token per request, or 96 MiB
at capacity 8,192. Batch-one generation may leave one reserved tail slot unused
because the final sampled token need not be fed back into the model.

Each layer copies rotated K and V to the pending tail. Length becomes public
only after all layers and logits succeed. Overflow is rejected before mutation;
partial synchronous failures leave the committed prefix unchanged. Reset retains
storage but hides prior positions; close drops the storage reference and is
idempotent. Generation closes its cache in a finally block, including on callback
failure and KeyboardInterrupt. PyTorch manages device allocation/stream lifetimes;
there is no custom allocator or safe simultaneous multi-stream mutation contract.

Request cache handles are bound to their originating model and batch size.
Wrong model, batch, dtype, device and closed handles are rejected. Unit tests
exercise failed appends, rollback, overflow, reuse after reset, pointer stability,
interleaved independent requests, partial publication and cleanup after errors.

The cache stores only 2 KV heads, but current SDPA execution expands them to 14
query heads. That creates temporary tensors and extra memory traffic each step.
There is no paged cache, prefix sharing, physical block pool, or fragmentation
metric yet. Tiny-model generation intentionally remains uncached.

## Observability and unified memory

Metrics record cache reserved bytes and an end-of-generation memory snapshot
while its cache remains live. MPS current allocated bytes describe tensor memory;
MPS driver bytes include allocator/backend overhead. Neither is a measured device
peak. Process peak RSS is the lifetime high-water mark, in bytes, not current
request memory. CPU checkpoint loading and initialization can affect that peak.
On unified memory, these counters overlap; do not sum them into a physical RAM
estimate. Model weights and driver working memory also count against the 24 GiB
machine budget. Loading a checkpoint reference alongside HELIX raises memory use.

## Future paged allocation

A logical block map must back real K/V tensors. Reserve all required blocks
before admission; exhaustion must preserve active ownership. Defer reuse until
in-flight readers finish. Check free + uniquely owned blocks = capacity. Track
occupied token slots, reserved slots, free blocks, high-water occupancy and
internal fragmentation. Prefix sharing/reference counting remains deferred.
