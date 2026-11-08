# Memory management

Current tensors are owned by PyTorch; generation retains one growing token tensor
and recomputes all layer activations. There is no preallocated KV memory yet.
No occupancy or fragmentation metric is claimed for this baseline.

A contiguous KV cache will allocate [layers, batch, heads, capacity, head_dim]
for K and V. Cache byte demand is 2 * layers * tokens * KV-heads * head-dim *
bytes-per-element. Future grouped-query models must use KV-heads, not Q-heads.
The executor must write one unique position exactly once before it becomes visible.

Paged allocation will map request logical blocks to physical blocks and back
real tensor storage. Allocation checks/reserves all required blocks before
mutation; exhaustion must leave active ownership intact. Release is idempotent
at the request lifecycle boundary and occurs only after device work completes.
Stream events must prevent reuse while an earlier kernel still reads a block.
Test a conservation invariant: free + uniquely owned physical blocks = capacity.
Track used token slots, reserved slots, free blocks, high-water occupancy and
internal fragmentation (reserved minus used slots). Prefix sharing is deferred.
