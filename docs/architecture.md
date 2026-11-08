# HELIX architecture

## Current implementation

HELIX owns the model forward pass, KV data, greedy generation and device policy.
PyTorch supplies tensor operators, SDPA and GEMM. Hugging Face Hub and
Safetensors supply checkpoint files; Transformers supplies the tokenizer/chat
template and a test-only model oracle. No external inference server or external
model execution is called from the production path.

Current data flow:

```text
Terminal / Python → pretrained loader + tokenizer → generate(Executor)
  → prompt prefill → request KV cache
  → one-token decode → request KV cache → logits → greedy token → output
```

The original tiny FP32 model and independent numerical reference remain intact.
The current pretrained target supersedes the earlier GPT-2 roadmap choice.

## Contracts and invariants

| Component | API | Responsibility / invariant |
| --- | --- | --- |
| QwenConfig | from_dict, frozen fields | Validate Qwen2 full attention, SiLU, ordinary RoPE, integral GQA dimensions |
| Qwen2Transformer | forward(ids, cache=None, last_only=False) | HELIX RMSNorm, GQA, half-split RoPE, SwiGLU, residuals, tied head; FP32 logits |
| Loader | load_weights, load_pretrained | Strict key/shape loading, tied weight identity, pinned safetensors, correct tokenizer and EOS list |
| PretrainedEngine | encode_chat, decode, executor | Coordinate model assets; use checkpoint's chat template |
| TorchExecutor | logits, next_logits, create_cache | Own placement/precision; expose explicit request KV handles; no hidden request state |
| ContiguousKVCache | begin, write, commit, rollback, reset, close | Fixed allocation; publish length after all layers; reject overflow/foreign ownership |
| generate | prompt, budget, EOS IDs, use_cache, on_token | Greedy loop; prefill once, then length-one forwards; always release cache |
| Runtime | resolve_device, synchronize, memory_snapshot | CPU/MPS/CUDA selection and telemetry independent of model/scheduler |
| Chat | helix-chat | Format history, display tokens, reset/exit; no model math |

Executor's configuration contract contains only vocabulary and context capacity.
The cache implementation is backend-independent PyTorch storage. A future CUDA
executor can implement the same operations without changing chat, tokenization,
or the generation loop. A future scheduler will own request handles and batching;
no concurrent scheduler is implemented today. An executor/model may have multiple
independent caches, but no thread-safety or simultaneous stream execution is
promised. Callers must not mutate/move weights while requests are active.

## Qwen2.5-0.5B-Instruct

Pinned revision: `7ae557604adf67be50417f59c2c2f167def9a775`.
[Published model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json):
24 layers, hidden width 896, FFN 4864, 14 query heads, 2 KV heads, head dimension
64, vocabulary 151936, RMS epsilon 1e-6, RoPE theta 1,000,000, context capacity
32768. Dense biased Q/K/V and bias-free output/FFN projections. Input embedding
and output head share one parameter. RMSNorm precedes attention and FFN, and a
final RMSNorm precedes the head. SwiGLU uses SiLU(gate) * up. RoPE rotates the
first/second half of a head, unlike the tiny model's adjacent-pair convention.
Checkpoint BF16 values are loaded as FP16 for MPS or FP32 for CPU.

Only full attention without RoPE scaling or sliding windows is supported. Other
Qwen2 configurations are structurally loadable if validated, but only this
checkpoint has full-model validation. No Qwen3, MoE, multimodal or GPT-2 adapter
is implemented. No remote code is trusted. One-file and indexed/sharded
safetensors are supported and tested; missing/unexpected weights fail strictly.

The loader instantiates modules on the meta device and assigns checkpoint tensors,
avoiding a second randomly initialized full-size model. A missing tied head entry
is reconstructed from the embedding; inconsistent separately stored head weights
are rejected. The head is re-tied after assignment. Tokenizer and generation EOS
configuration come from the same snapshot. Generation deliberately uses greedy
argmax, not the checkpoint's default sampling/repetition-penalty settings.

## Cached attention

Storage is [layers, K/V, batch, KV-heads, capacity, head-dimension]. K is rotated
before storage. Current position equals committed cache length. Queries use
absolute positions starting at that length. Pure prefill uses causal SDPA.
A length-one decode uses no causal mask, since all visible cached keys are valid.
An appended multi-token chunk uses an explicit absolute-position mask; SDPA's
upper-left non-square causal convention would otherwise hide valid prefix keys.
GQA currently expands KV heads for SDPA rather than requiring a backend-specific
GQA kernel. Only KV heads are stored persistently. This expansion is a known
bandwidth/allocation optimization opportunity.

A cache append has a private pending count; writes cannot change the committed
length. Full model success commits the append; synchronous failures roll back
publication. The tail can then be overwritten. Rollback does not repair fatal
asynchronous device faults. Cache buffers never grow or concatenate on decode.
Generation reserves prompt + output budget up front and closes the cache on EOS,
length, exceptions or consumer interruption. No K/V is shared between requests.

Generation projects only the final hidden position to the large vocabulary, so
prefill avoids materializing [prompt length, vocabulary] logits. logits() remains
a full-logit API for correctness tests. Equal-length unpadded model batches are
supported; public generation remains a single request. Padding and heterogeneous
batch attention masks are not implemented.

## Backend and roadmap

MPS and CPU FP32/FP16 use the same model logic. Device selection is explicit or
`auto` (CUDA → MPS → CPU). CUDA uses ordinary PyTorch operators but remains
unvalidated locally. No automatic CPU operator fallback is allowed on MPS.
See [Apple Silicon notes](apple-silicon.md) for precision and validation limits.

Next steps: profile the real cached path, implement scheduler admission/lifecycle,
then paged ownership plus block-aware attention. Retain this contiguous path as
the oracle. On NVIDIA access, introduce registered CUDA operators, sanitizer
checks and profiler evidence before claiming kernel performance. Keep library
GEMM. Serving will translate requests/events and remain separate from execution.

## Tiny baseline retained

Tiny defaults: vocabulary 259, width 64, 2 layers, 4 heads, FFN 128, context 256,
RMS epsilon 1e-5, theta 10000, adjacent-pair RoPE, bias-free projections, untied
head, no dropout. ByteTokenizer is only for that random-weight model. Tiny
execution is FP32 and uncached; it retains the independently written explicit
attention oracle. FP32 CPU tolerances: rtol=1e-5, atol=2e-6. Initialization restores
CPU RNG state. Exact cross-version/device bit identity is not promised.
