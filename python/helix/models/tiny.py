"""Documented tiny RoPE decoder; random weights, no pretrained compatibility promise."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 259
    hidden_size: int = 64
    num_heads: int = 4
    num_layers: int = 2
    intermediate_size: int = 128
    max_seq_len: int = 256
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self):
        for name in ('vocab_size', 'hidden_size', 'num_heads', 'num_layers',
                     'intermediate_size', 'max_seq_len'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise ValueError('head dimension must be integral and even')
        if not math.isfinite(self.rms_eps) or self.rms_eps <= 0:
            raise ValueError('rms_eps must be finite and positive')
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError('rope_theta must be finite and positive')


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


def apply_rope(x, theta):
    """Rotate adjacent pairs; x has shape [batch, heads, sequence, head_dim]."""
    width = x.shape[-1]
    freq = theta ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
    angles = torch.outer(torch.arange(x.shape[-2], device=x.device, dtype=torch.float32), freq)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.config.num_heads,
                                 width // self.config.num_heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, self.config.rope_theta), apply_rope(k, self.config.rope_theta)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.output(out.transpose(1, 2).contiguous().view(batch, length, width))


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_eps)
        self.attention = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_eps)
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        h = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class TinyTransformer(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def deterministic(cls, config=ModelConfig(), seed=0):
        # Construct on CPU, isolating initialization from the caller's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return cls(config).eval()

    def forward(self, token_ids):
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise ValueError('token_ids must be a rank-2 int64 tensor [batch, sequence]')
        if token_ids.shape[0] == 0 or not 1 <= token_ids.shape[1] <= self.config.max_seq_len:
            raise ValueError('empty batch or sequence outside model context limit')
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.config.vocab_size):
            raise ValueError('token ID outside vocabulary')
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x)).float()
