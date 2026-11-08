import pytest
import torch
from helix import ModelConfig, TinyTransformer
from helix.models.tiny import RMSNorm, apply_rope
from helix.reference.transformer import forward_reference


@pytest.mark.parametrize('length', [1, 2, 7, 32])
def test_full_logits_match_independent_reference(model, length):
    ids = torch.arange(2 * length).reshape(2, length) % model.config.vocab_size
    with torch.inference_mode():
        actual, expected = model(ids), forward_reference(model, ids)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)


def test_causality(model):
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    changed = torch.tensor([[1, 2, 3, 9, 8]])
    torch.testing.assert_close(model(ids)[:, :3], model(changed)[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(model(ids[:, :3]), model(ids)[:, :3], rtol=1e-5, atol=2e-6)


def test_batch_sequences_are_independent(model):
    ids = torch.tensor([[1, 2, 3], [9, 8, 7]])
    batched = model(ids)
    for i in range(2):
        torch.testing.assert_close(batched[i:i+1], model(ids[i:i+1]), rtol=1e-5, atol=2e-6)


def test_rope_preserves_norm_and_position_zero():
    x = torch.linspace(-2, 2, 2*3*7*8).reshape(2, 3, 7, 8)
    y = apply_rope(x, 10000.0)
    torch.testing.assert_close(x.square().sum(-1), y.square().sum(-1))
    torch.testing.assert_close(y[:, :, 0], x[:, :, 0], rtol=0, atol=0)


def test_rmsnorm_zero_and_known_input():
    op = RMSNorm(4, 1e-5)
    x = torch.tensor([[1., 2., 3., 4.], [0., 0., 0., 0.]])
    expected = x.double() / (x.double().square().mean(-1, keepdim=True) + 1e-5).sqrt()
    torch.testing.assert_close(op(x), expected.float())


def test_initialization_deterministic_and_rng_isolated(model):
    state = torch.random.get_rng_state().clone()
    other = TinyTransformer.deterministic(model.config, seed=42)
    assert torch.equal(state, torch.random.get_rng_state())
    for key, value in model.state_dict().items():
        assert torch.equal(value, other.state_dict()[key])


@pytest.mark.parametrize('kwargs', [{'hidden_size': 30}, {'num_heads': 0},
    {'max_seq_len': -1}, {'num_layers': 1.5}, {'rms_eps': float('nan')}, {'rope_theta': 0}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize('ids', [torch.tensor([1, 2]), torch.ones(1, 2),
    torch.tensor([[-1]]), torch.tensor([[31]]), torch.empty(1, 0, dtype=torch.long),
    torch.zeros(1, 33, dtype=torch.long), torch.empty(0, 2, dtype=torch.long)])
def test_invalid_model_inputs(model, ids):
    with pytest.raises(ValueError):
        model(ids)
