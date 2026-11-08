import json
import pytest
import torch
pytest.importorskip('transformers')
pytest.importorskip('safetensors')
from safetensors.torch import save_file
from helix.models.pretrained import load_weights
from helix.models.qwen2 import QwenConfig, Qwen2Transformer


def write_checkpoint(path, sharded=False):
    raw = dict(model_type='qwen2', vocab_size=47, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=32, tie_word_embeddings=True, rope_theta=1000000.)
    torch.manual_seed(12)
    model = Qwen2Transformer(QwenConfig.from_dict(raw)).eval()
    state = {k: v.clone() for k, v in model.state_dict().items() if k != 'lm_head.weight'}
    (path / 'config.json').write_text(json.dumps(raw))
    if not sharded:
        save_file(state, path / 'model.safetensors')
    else:
        items = list(state.items())
        groups = [dict(items[::2]), dict(items[1::2])]
        mapping = {}
        for index, group in enumerate(groups):
            name = f'model-{index}.safetensors'
            save_file(group, path / name)
            mapping.update({k: name for k in group})
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    return model


@pytest.mark.parametrize('sharded', [False, True])
@torch.inference_mode()
def test_safetensors_roundtrip_and_tie(tmp_path, sharded):
    expected = write_checkpoint(tmp_path, sharded)
    actual = load_weights(tmp_path)
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(actual(ids), expected(ids), rtol=0, atol=0)
    assert actual.lm_head.weight is actual.model.embed_tokens.weight
    assert all(p.device.type == 'cpu' for p in actual.parameters())


def test_missing_weights_fail_strictly(tmp_path):
    model = write_checkpoint(tmp_path)
    state = {k: v.clone() for k, v in model.state_dict().items()
             if k not in ('lm_head.weight', 'model.norm.weight')}
    save_file(state, tmp_path / 'model.safetensors')
    with pytest.raises(RuntimeError, match='Missing key'):
        load_weights(tmp_path)
