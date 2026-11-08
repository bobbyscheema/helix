import pytest
import torch
from helix.engine.runtime import resolve_device
from helix import TorchExecutor


def test_mps_availability_error(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='Metal acceleration is unavailable'):
        resolve_device('mps')


def test_mps_hidden_fallback_rejected(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(RuntimeError, match='hidden CPU'):
        resolve_device('mps')


def test_unsupported_mps_operator_has_actionable_error(model, monkeypatch):
    executor = TorchExecutor(model)
    executor.device = torch.device('mps')
    def fail(*args, **kwargs):
        raise NotImplementedError('test operator not implemented for MPS')
    monkeypatch.setattr(executor.model, 'forward', fail)
    # Stub tensor transfer so this test also runs on non-Apple hosts.
    class TensorStub:
        def to(self, device):
            return self
    with pytest.raises(RuntimeError, match='Retry with --device cpu'):
        executor.logits(TensorStub())
