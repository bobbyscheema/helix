import pytest
import torch
from helix import TinyTransformer, TorchExecutor


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='NVIDIA CUDA hardware unavailable')
def test_cuda_logits_match_cpu(model):
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = TorchExecutor(model).logits(ids)
    gpu_model = TinyTransformer.deterministic(model.config, seed=42)
    actual = TorchExecutor(gpu_model, 'cuda').logits(ids).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
