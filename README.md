# [HELIX]([url](https://github.com/bobbyscheema/helix))

A learning-focused transformer inference engine built directly on PyTorch,
C++ and eventually CUDA. HELIX now runs **Qwen2.5-0.5B-Instruct on Apple Silicon
MPS**, with its own transformer forward pass, contiguous KV cache and greedy
decoding loop. Hugging Face provides downloads/tokenization and the test oracle;
no external model's `generate()` or forward pass is used for HELIX inference.

## Run pretrained chat

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,pretrained]'
helix-hardware
helix-chat --device mps
```

The first run downloads approximately 1 GB of weights plus tokenizer files at a
pinned checkpoint revision. Commands: `/reset`, `/exit`. Multi-turn history uses
the model's chat template. Each turn prefills history once, then decodes one
new token at a time with KV caching. Partial UTF-8 tokens are buffered for display.

```sh
helix-chat --device mps --prompt 'What is the capital of France? Answer in one sentence.'
helix-chat --device cpu --dtype float32 --prompt 'What is 2 + 2?'
helix-chat --device mps --local-files-only --prompt 'Explain GPU memory.' --json
```

`auto` selects CUDA, then MPS, then CPU; the CLI defaults to `auto`. MPS defaults
to FP16, CPU to FP32. Metrics on stderr show total/decode tokens per second,
model TTFT, KV bytes, device tensor allocation and process peak RSS. `--no-cache`
selects full-prefix recomputation for comparison. The default operational context
cap is 8,192 tokens including the output budget; oversized conversations fail
with an actionable error instead of silent truncation. Longer contexts have not
been performance-validated.

## Python API

```python
from helix import generate
from helix.models.pretrained import load_pretrained

engine = load_pretrained(device="mps")
ids = engine.encode_chat([
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Why does a KV cache help inference?"},
])
result = generate(engine.executor, ids, max_new_tokens=128,
                  eos_token_id=engine.eos_token_ids)
print(engine.decode(result.output_token_ids))
print(result.metrics)
```

## Verify and benchmark

```sh
python -m pytest -q
HELIX_TEST_PRETRAINED=1 python -m pytest -q tests/integration/test_pretrained_qwen.py
python benchmarks/pretrained/benchmark.py --device mps --local-files-only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Full checkpoint tests require the weights already downloaded. Ordinary tests are
offline and use small configurations. MPS/CUDA tests skip when their hardware is
unavailable. The original deterministic random-model demo remains available:
`helix-demo --prompt 'Hello HELIX'`; its output is intentionally meaningless.

Read [architecture](docs/architecture.md), [Apple Silicon validation and limitations](docs/apple-silicon.md),
[milestones](docs/milestones.md), [memory](docs/memory-management.md),
[scheduling](docs/scheduling.md), and [benchmarking](docs/benchmarking.md).

Current limits: one generation request at a time, no continuous scheduler or HTTP
server, no paged allocation, no custom Metal/CUDA kernels, no quantization or
sampling, and no persistent KV reuse across chat turns. This is not production
ready. Unsupported MPS operations fail explicitly; select CPU to retry. Hidden
MPS CPU fallback is rejected. CUDA remains untested without NVIDIA hardware.
MIT licensed.
