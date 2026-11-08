import pytest
import torch
pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM
from helix.models.qwen2 import QwenConfig, Qwen2Transformer


@pytest.fixture
def qwen_pair():
    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, tie_word_embeddings=True,
        rope_theta=1000000., attention_dropout=0.)
    config._attn_implementation = 'eager'
    reference = Qwen2ForCausalLM(config).eval()
    own = Qwen2Transformer(QwenConfig.from_dict(config.to_dict())).eval()
    own.load_state_dict(reference.state_dict(), strict=True)
    return own, reference


@pytest.mark.parametrize('length', [1, 3, 17, 64])
@torch.inference_mode()
def test_qwen_full_logits_against_transformers(qwen_pair, length):
    own, reference = qwen_pair
    ids = torch.arange(2 * length).reshape(2, length) % 97
    actual = own(ids)
    expected = reference(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
    assert own.lm_head.weight is own.model.embed_tokens.weight


@pytest.mark.parametrize('chunks', [[1, 1, 1, 1, 1], [3, 2, 4], [1, 7, 1]])
@torch.inference_mode()
def test_cached_logits_match_full_and_reference(qwen_pair, chunks):
    own, reference = qwen_pair
    ids = torch.arange(2 * sum(chunks)).reshape(2, -1) % 97
    expected = reference(ids, use_cache=False).logits
    cache = own.create_cache(sum(chunks), batch_size=2)
    address = cache.storage.data_ptr()
    outputs = []
    start = 0
    for count in chunks:
        outputs.append(own(ids[:, start:start+count], cache))
        start += count
        assert cache.length == start
        assert cache.storage.data_ptr() == address
    torch.testing.assert_close(torch.cat(outputs, 1), expected, rtol=1e-4, atol=2e-6)
    cache.close()
    assert cache.nbytes == 0


@torch.inference_mode()
def test_cache_failure_reset_ownership(qwen_pair):
    own, _ = qwen_pair
    cache = own.create_cache(4)
    own(torch.tensor([[1, 2, 3]]), cache)
    with pytest.raises(ValueError, match='capacity'):
        own(torch.tensor([[4, 5]]), cache)
    assert cache.length == 3
    other = Qwen2Transformer(own.config)
    with pytest.raises(ValueError, match='different model'):
        other(torch.tensor([[4]]), cache)
    # A layer failure must not publish partial writes.
    def fail(*args, **kwargs):
        raise RuntimeError('injected layer failure')
    hook = own.model.layers[1].register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match='injected'):
        own(torch.tensor([[4]]), cache)
    hook.remove()
    assert cache.length == 3
    actual = own(torch.tensor([[4]]), cache)
    torch.testing.assert_close(actual, own(torch.tensor([[1, 2, 3, 4]]))[:, -1:], rtol=1e-4, atol=2e-6)
    cache.reset()
    assert cache.length == 0
    torch.testing.assert_close(own(torch.tensor([[9]]), cache), own(torch.tensor([[9]])))
    cache.close()
    cache.close()
    with pytest.raises(RuntimeError, match='closed'):
        own(torch.tensor([[4]]), cache)


@pytest.mark.parametrize('change', [{'use_sliding_window': True}, {'rope_scaling': {'type': 'linear', 'factor': 2}},
    {'hidden_act': 'gelu'}, {'model_type': 'llama'}, {'num_key_value_heads': 3}])
def test_unsupported_configs(qwen_pair, change):
    _, ref = qwen_pair
    raw = ref.config.to_dict()
    raw.update(change)
    with pytest.raises(ValueError):
        QwenConfig.from_dict(raw)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
@torch.inference_mode()
@pytest.mark.parametrize('dtype,atol', [(torch.float32, 1e-5), (torch.float16, 5e-4)])
def test_mps_qwen_cache_and_greedy(qwen_pair, dtype, atol):
    from helix import TorchExecutor, generate
    own, reference = qwen_pair
    ids = torch.tensor([[1, 7, 3, 8]])
    expected = reference(ids, use_cache=False).logits
    executor = TorchExecutor(own, 'mps', dtype)
    torch.testing.assert_close(executor.logits(ids).cpu(), expected, rtol=2e-3, atol=atol)
    cached = generate(executor, ids[0].tolist(), 8)
    uncached = generate(executor, ids[0].tolist(), 8, use_cache=False)
    assert cached.output_token_ids == uncached.output_token_ids
    assert cached.metrics.cache_bytes > 0
    assert uncached.metrics.cache_bytes == 0
    assert cached.metrics.time_to_first_token_seconds > 0


@torch.inference_mode()
def test_generation_uses_single_token_decode_and_cleans_cache(qwen_pair, monkeypatch):
    from helix import TorchExecutor, generate
    own, reference = qwen_pair
    executor = TorchExecutor(own)
    caches, lengths = [], []
    original = executor.create_cache
    def track_cache(capacity):
        cache = original(capacity)
        caches.append(cache)
        return cache
    monkeypatch.setattr(executor, 'create_cache', track_cache)
    hook = own.register_forward_pre_hook(lambda module, args: lengths.append(args[0].shape[1]))
    actual = generate(executor, [1, 2, 3], 6, (95, 96))
    hook.remove()
    assert lengths == [3] + [1] * (len(actual.output_token_ids) - 1)
    assert caches[0].storage is None
    ids = torch.tensor([[1, 2, 3]])
    expected = []
    for _ in range(6):
        token = int(reference(ids, use_cache=False).logits[0, -1].argmax())
        expected.append(token)
        if token in (95, 96):
            break
        ids = torch.cat((ids, torch.tensor([[token]])), 1)
    assert actual.output_token_ids == tuple(expected)
    def interrupted(token):
        raise RuntimeError('consumer disconnected')
    with pytest.raises(RuntimeError, match='consumer disconnected'):
        generate(executor, [4, 5], 3, on_token=interrupted)
    assert caches[-1].storage is None
    assert generate(executor, [1, 2, 3], 6, (95, 96)).output_token_ids == actual.output_token_ids


@torch.inference_mode()
def test_interleaved_request_caches_are_independent(qwen_pair):
    own, _ = qwen_pair
    first, second = own.create_cache(8), own.create_cache(8)
    own(torch.tensor([[1, 2]]), first)
    own(torch.tensor([[7, 8, 9]]), second)
    a = own(torch.tensor([[3]]), first)
    b = own(torch.tensor([[10]]), second)
    torch.testing.assert_close(a, own(torch.tensor([[1, 2, 3]]))[:, -1:], rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(b, own(torch.tensor([[7, 8, 9, 10]]))[:, -1:], rtol=1e-4, atol=2e-6)
    first.close()
    assert second.length == 4
    assert second.storage is not None
    second.close()
