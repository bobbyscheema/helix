"""Slow explicit FP32 oracle, sharing weights but no model operator implementations."""
import math
import torch
from torch.nn import functional as F


def forward_reference(model, tokens):
    def norm(x, module):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + module.eps) * module.weight

    def rotate(x):
        # Explicit pair loop, intentionally separate from vectorized model RoPE.
        result = torch.empty_like(x)
        positions = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)
        for i in range(0, x.shape[-1], 2):
            angle = positions / model.config.rope_theta ** (i / x.shape[-1])
            c, s = angle.cos(), angle.sin()
            result[..., i] = x[..., i] * c - x[..., i + 1] * s
            result[..., i + 1] = x[..., i] * s + x[..., i + 1] * c
        return result

    x = F.embedding(tokens, model.embedding.weight)
    b, t, h = x.shape
    heads = model.config.num_heads
    mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
    for layer in model.layers:
        qkv = F.linear(norm(x, layer.attention_norm), layer.attention.qkv.weight)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (z.reshape(b, t, heads, h // heads).transpose(1, 2) for z in (q, k, v))
        q, k = rotate(q), rotate(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(h // heads)
        probabilities = scores.masked_fill(mask, float('-inf')).softmax(-1)
        out = (probabilities @ v).transpose(1, 2).reshape(b, t, h)
        x = x + F.linear(out, layer.attention.output.weight)
        z = norm(x, layer.ffn_norm)
        x = x + F.linear(F.silu(F.linear(z, layer.gate.weight)) * F.linear(z, layer.up.weight), layer.down.weight)
    return F.linear(norm(x, model.norm), model.lm_head.weight)
