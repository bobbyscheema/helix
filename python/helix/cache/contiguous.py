"""Request-owned, bounded KV storage with transactional length publication."""
import torch


class ContiguousKVCache:
    def __init__(self, *, layers, batch_size, kv_heads, capacity, head_dim,
                 device, dtype, owner):
        dimensions = (layers, batch_size, kv_heads, capacity, head_dim)
        if any(type(n) is not int or n <= 0 for n in dimensions):
            raise ValueError('cache dimensions must be positive integers')
        self.owner = owner
        self.capacity = capacity
        self.batch_size = batch_size
        self.num_layers = layers
        self.length = 0
        self._pending = None
        self._written = set()
        self.storage = torch.empty(layers, 2, batch_size, kv_heads, capacity, head_dim,
                                   device=device, dtype=dtype)

    @property
    def nbytes(self):
        return 0 if self.storage is None else self.storage.numel() * self.storage.element_size()

    def begin(self, count):
        if self.storage is None:
            raise RuntimeError('cache is closed')
        if self._pending is not None:
            raise RuntimeError('cache already has an active append')
        if type(count) is not int or count <= 0 or self.length + count > self.capacity:
            raise ValueError('KV cache capacity exceeded or invalid append length')
        self._pending = count
        self._written.clear()
        return self.length

    def write(self, layer, key, value):
        if self._pending is None or not 0 <= layer < self.num_layers or layer in self._written:
            raise RuntimeError('invalid or duplicate cache layer write')
        start, end = self.length, self.length + self._pending
        destination = self.storage[layer, :, :, :, start:end, :]
        if key.shape != destination[0].shape or value.shape != key.shape:
            raise ValueError('cache append tensor shape mismatch')
        if any(t.device != self.storage.device or t.dtype != self.storage.dtype for t in (key, value)):
            raise ValueError('cache append device/dtype mismatch')
        destination[0].copy_(key)
        destination[1].copy_(value)
        self._written.add(layer)
        return self.storage[layer, 0, :, :, :end], self.storage[layer, 1, :, :, :end]

    def commit(self):
        if self._pending is None or len(self._written) != self.num_layers:
            raise RuntimeError('cannot publish incomplete KV append')
        self.length += self._pending
        self.rollback()

    def rollback(self):
        # Only committed positions are visible; overwritten tail slots are reusable.
        self._pending = None
        self._written.clear()

    def reset(self):
        if self.storage is None:
            raise RuntimeError('cache is closed')
        self.rollback()
        self.length = 0

    def close(self):
        self.rollback()
        self.storage = None
        self.length = 0
