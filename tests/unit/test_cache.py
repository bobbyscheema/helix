import pytest
import torch
from helix.cache.contiguous import ContiguousKVCache


def test_cache_publication_and_reusable_tail():
    cache = ContiguousKVCache(layers=2, batch_size=1, kv_heads=1, capacity=4,
        head_dim=2, device='cpu', dtype=torch.float32, owner=object())
    assert cache.nbytes == 2 * 2 * 1 * 1 * 4 * 2 * 4
    key = torch.tensor([[[[1., 2.], [3., 4.]]]])
    cache.begin(2)
    cache.write(0, key, key + 1)
    assert cache.length == 0
    with pytest.raises(RuntimeError, match='incomplete'):
        cache.commit()
    with pytest.raises(RuntimeError, match='duplicate'):
        cache.write(0, key, key)
    cache.rollback()
    cache.begin(2)
    cache.write(0, key * 2, key)
    cache.write(1, key * 3, key)
    cache.commit()
    assert cache.length == 2
    torch.testing.assert_close(cache.storage[0, 0, :, :, :2], key * 2)
    with pytest.raises(ValueError, match='capacity'):
        cache.begin(3)
    assert cache.length == 2
    cache.begin(2)
    with pytest.raises(ValueError, match='shape'):
        cache.write(0, key[:, :, :1], key[:, :, :1])
    cache.rollback()
    assert cache.length == 2
