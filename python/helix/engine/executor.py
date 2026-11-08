"""Execution boundary. This baseline owns weights but allocates no KV cache."""
from typing import Protocol
import torch
from helix.models.tiny import ModelConfig, TinyTransformer


class Executor(Protocol):
    config: ModelConfig
    device: torch.device

    def logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return FP32 logits [batch, sequence, vocabulary]."""
        ...


class TorchExecutor:
    def __init__(self, model: TinyTransformer, device='cpu', dtype=torch.float32):
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('supported execution devices are cpu and cuda')
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but no CUDA device is available')
        if dtype != torch.float32:
            raise ValueError('Phase 1 supports FP32 only; mixed precision needs validation')
        self.model = model.to(device=self.device, dtype=dtype).eval()
        self.config = model.config

    @torch.inference_mode()
    def logits(self, token_ids):
        return self.model(token_ids.to(self.device))
