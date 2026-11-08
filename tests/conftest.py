import pytest
import torch
from helix import ModelConfig, TinyTransformer


@pytest.fixture(scope='session', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model():
    return TinyTransformer.deterministic(ModelConfig(vocab_size=31, hidden_size=32,
        num_heads=4, num_layers=2, intermediate_size=48, max_seq_len=32), seed=42)
