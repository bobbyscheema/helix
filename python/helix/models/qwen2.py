"""HELIX Qwen2 dense decoder. No Transformers model code is executed here."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from helix.cache.contiguous import ContiguousKVCache
from helix.models.tiny import RMSNorm


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    num_layers: int
    intermediate_size: int
    max_seq_len: int
    rms_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True

    def __post_init__(self):
        for name in ('vocab_size', 'hidden_size', 'num_heads', 'num_kv_heads',
                     'num_layers', 'intermediate_size', 'max_seq_len'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.hidden_size % self.num_heads or self.head_dim % 2 or self.num_heads % self.num_kv_heads:
            raise ValueError('invalid head dimensions or grouped-query head ratio')
        if any(not math.isfinite(x) or x <= 0 for x in (self.rms_eps, self.rope_theta)):
            raise ValueError('epsilon and RoPE theta must be finite and positive')

    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dict(cls, raw):
        if raw.get('model_type') != 'qwen2' or raw.get('hidden_act', 'silu') != 'silu':
            raise ValueError('only dense Qwen2 with SiLU is supported')
        if raw.get('use_sliding_window') or raw.get('rope_scaling'):
            raise ValueError('sliding window and scaled RoPE are not supported')
        if any(x != 'full_attention' for x in raw.get('layer_types', [])):
            raise ValueError('only full attention layers are supported')
        if raw.get('head_dim', raw['hidden_size'] // raw['num_attention_heads']) != raw['hidden_size'] // raw['num_attention_heads']:
            raise ValueError('custom head_dim is unsupported')
        return cls(vocab_size=raw['vocab_size'], hidden_size=raw['hidden_size'],
                   num_heads=raw['num_attention_heads'], num_kv_heads=raw['num_key_value_heads'],
                   num_layers=raw['num_hidden_layers'], intermediate_size=raw['intermediate_size'],
                   max_seq_len=raw['max_position_embeddings'], rms_eps=raw.get('rms_norm_eps', 1e-6),
                   rope_theta=raw.get('rope_theta', 10000.0),
                   tie_word_embeddings=raw.get('tie_word_embeddings', False))


def rotary_tables(config, start, length, device, dtype):
    frequency = 1.0 / (config.rope_theta **
        (torch.arange(0, config.head_dim, 2, device=device, dtype=torch.float32) / config.head_dim))
    angle = torch.arange(start, start + length, device=device, dtype=torch.float32)[:, None] * frequency
    angle = torch.cat((angle, angle), dim=-1)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


class QwenAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        kv_width = config.num_kv_heads * config.head_dim
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x, cos, sin, mask, causal, cache, layer):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.config.num_heads, -1).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.config.num_kv_heads, -1).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.config.num_kv_heads, -1).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.write(layer, k, v)
        # Portable GQA fallback: store only KV heads, expand for attention execution.
        repeats = self.config.num_heads // self.config.num_kv_heads
        k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                dropout_p=0.0, is_causal=causal)
        return self.o_proj(result.transpose(1, 2).reshape(b, t, self.config.hidden_size))


class QwenMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = QwenAttention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_eps)
        self.mlp = QwenMLP(config)

    def forward(self, x, **kwargs):
        x = x + self.self_attn(self.input_layernorm(x), **kwargs)
        return x + self.mlp(self.post_attention_layernorm(x))


class QwenBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(QwenLayer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_eps)


class Qwen2Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = QwenBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._cache_owner = object()

    def create_cache(self, capacity, batch_size=1):
        if type(capacity) is not int or not 1 <= capacity <= self.config.max_seq_len:
            raise ValueError('invalid KV capacity for model context')
        weight = self.model.embed_tokens.weight
        return ContiguousKVCache(layers=self.config.num_layers, batch_size=batch_size,
            kv_heads=self.config.num_kv_heads, capacity=capacity, head_dim=self.config.head_dim,
            device=weight.device, dtype=weight.dtype, owner=self._cache_owner)

    def forward(self, token_ids, cache=None, last_only=False):
        if token_ids.ndim != 2 or token_ids.dtype != torch.long or min(token_ids.shape) == 0:
            raise ValueError('token_ids must be nonempty rank-2 int64')
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.config.vocab_size):
            raise ValueError('token ID outside vocabulary')
        length = token_ids.shape[1]
        start = 0
        if cache is not None:
            if cache.owner is not self._cache_owner or cache.batch_size != token_ids.shape[0]:
                raise ValueError('cache belongs to a different model or batch')
            if cache.storage is not None and (cache.storage.device != self.model.embed_tokens.weight.device or
                                              cache.storage.dtype != self.model.embed_tokens.weight.dtype):
                raise ValueError('cache device/dtype differs from model')
            start = cache.length
        if start + length > self.config.max_seq_len:
            raise ValueError('model context exceeded')
        if cache is not None:
            cache.begin(length)
        try:
            x = self.model.embed_tokens(token_ids)
            cos, sin = rotary_tables(self.config, start, length, x.device, x.dtype)
            # SDPA's non-square is_causal uses upper-left alignment, wrong for decode.
            # Single-token decode sees all committed/current keys. Offset chunks need a mask.
            causal, mask = start == 0, None
            if start > 0 and length > 1:
                query_positions = torch.arange(start, start + length, device=x.device)
                key_positions = torch.arange(start + length, device=x.device)
                mask = key_positions[None, :] <= query_positions[:, None]
            for index, layer in enumerate(self.model.layers):
                x = layer(x, cos=cos, sin=sin, mask=mask, causal=causal, cache=cache, layer=index)
            if last_only:
                x = x[:, -1:]
            result = self.lm_head(self.model.norm(x)).float()
            if cache is not None:
                cache.commit()
            return result
        except BaseException:
            if cache is not None:
                cache.rollback()
            raise
