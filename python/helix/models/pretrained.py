"""Safetensors loader and tokenizer only; no external model execution."""
from dataclasses import dataclass
import json
from pathlib import Path
import torch
from helix.engine.executor import TorchExecutor
from helix.engine.runtime import resolve_device
from helix.models.qwen2 import QwenConfig, Qwen2Transformer

DEFAULT_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
DEFAULT_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


@dataclass
class PretrainedEngine:
    executor: TorchExecutor
    tokenizer: object
    eos_token_ids: tuple[int, ...]
    model_path: Path
    revision: str

    def encode_chat(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def checkpoint_path(model=DEFAULT_MODEL, revision=DEFAULT_REVISION, local_files_only=False):
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, revision=revision, local_files_only=local_files_only,
        allow_patterns=['*.json', '*.safetensors', 'tokenizer*', 'vocab.json', 'merges.txt']))


def load_weights(path, dtype=torch.float32):
    from safetensors.torch import load_file
    path = Path(path)
    config = QwenConfig.from_dict(json.loads((path / 'config.json').read_text()))
    index_path = path / 'model.safetensors.index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())['weight_map']
        filenames = sorted(set(index.values()))
        if any(Path(name).name != name for name in filenames):
            raise ValueError('checkpoint shard names must be plain filenames')
    else:
        filenames = ['model.safetensors']
    state = {}
    for filename in filenames:
        tensors = load_file(str(path / filename), device='cpu')
        if state.keys() & tensors.keys():
            raise ValueError('duplicate tensors in checkpoint shards')
        state.update({name: value.to(dtype) for name, value in tensors.items()})
    if config.tie_word_embeddings:
        embedding = state['model.embed_tokens.weight']
        if 'lm_head.weight' in state and not torch.equal(state['lm_head.weight'], embedding):
            raise ValueError('checkpoint declares tied embeddings but head weights differ')
        state['lm_head.weight'] = embedding
    # No random full-size initialization and no Transformers model instance.
    with torch.device('meta'):
        model = Qwen2Transformer(config)
    model.load_state_dict(state, strict=True, assign=True)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.eval()


def load_pretrained(model=DEFAULT_MODEL, *, revision=DEFAULT_REVISION, device='auto',
                    dtype=None, local_files_only=False):
    from transformers import AutoTokenizer
    device = resolve_device(device)
    dtype = dtype or (torch.float32 if device.type == 'cpu' else torch.float16)
    if dtype not in (torch.float32, torch.float16):
        raise ValueError('pretrained inference supports float32 and float16')
    path = checkpoint_path(model, revision, local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    own_model = load_weights(path, dtype)
    executor = TorchExecutor(own_model, device, dtype)
    generation_path = path / 'generation_config.json'
    generation_config = json.loads(generation_path.read_text()) if generation_path.exists() else {}
    eos = generation_config.get('eos_token_id', tokenizer.eos_token_id)
    eos = (eos,) if isinstance(eos, int) else tuple(eos or ())
    if not eos or any(type(i) is not int or not 0 <= i < executor.config.vocab_size for i in eos):
        raise ValueError('invalid checkpoint EOS configuration')
    return PretrainedEngine(executor, tokenizer, eos, path,
                            path.name if len(path.name) == 40 else 'local-unversioned')
