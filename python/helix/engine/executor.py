"""Model/device execution boundary. Request KV state is explicit and independently owned."""
from typing import Protocol
import torch
from helix.engine.runtime import resolve_device
from helix.models.tiny import TinyTransformer


class ModelDimensions(Protocol):
    vocab_size: int
    max_seq_len: int


class Executor(Protocol):
    config: ModelDimensions
    device: torch.device
    supports_cache: bool

    def logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return FP32 logits [batch, sequence, vocabulary]."""
        ...

    def next_logits(self, token_ids: torch.Tensor, cache=None) -> torch.Tensor:
        """Return FP32 final-position logits [batch, vocabulary], appending to cache."""
        ...

    def create_cache(self, capacity: int):
        ...


class TorchExecutor:
    def __init__(self, model, device='cpu', dtype=torch.float32):
        self.device = resolve_device(device)
        if dtype not in (torch.float32, torch.float16):
            raise ValueError('supported dtypes are float32 and float16')
        if isinstance(model, TinyTransformer) and dtype != torch.float32:
            raise ValueError('tiny reference model supports FP32 only')
        self.model = model.to(device=self.device, dtype=dtype).eval()
        self.config = model.config
        self.dtype = dtype
        self.supports_cache = callable(getattr(model, 'create_cache', None))

    def create_cache(self, capacity):
        if not self.supports_cache:
            raise ValueError('this model does not support KV caching')
        return self.model.create_cache(capacity)

    def _execute(self, token_ids, *, cache=None, last_only=False):
        try:
            ids = token_ids.to(self.device)
            if self.supports_cache:
                return self.model(ids, cache=cache, last_only=last_only)
            if cache is not None:
                raise ValueError('this model does not support KV caching')
            return self.model(ids)
        except (NotImplementedError, RuntimeError) as exc:
            message = str(exc).lower()
            if self.device.type == 'mps' and ('not implemented' in message or 'not supported' in message):
                raise RuntimeError(f'MPS operator unsupported: {exc}. Retry with --device cpu --dtype float32; no automatic fallback was performed.') from exc
            raise

    @torch.inference_mode()
    def logits(self, token_ids):
        return self._execute(token_ids)

    @torch.inference_mode()
    def next_logits(self, token_ids, cache=None):
        return self._execute(token_ids, cache=cache, last_only=True)[:, -1]
