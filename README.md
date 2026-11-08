# HELIX

A learning-focused transformer inference engine built incrementally in Python,
C++ and CUDA. The current baseline is a working tiny random-weight decoder with
FP32 reference tests, greedy generation and CPU benchmarks. GPT-2 support, CUDA
operators, KV caching and concurrent scheduling remain on the roadmap.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
helix-hardware
helix-demo --prompt 'Hello HELIX' --max-new-tokens 16
python examples/generate.py
python -m pytest -q
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
python benchmarks/latency/baseline.py --threads 1 --runs 10
```

The demo prints generated token IDs and decoded bytes. Random weights produce
arbitrary output, not useful language. No model download is needed. CPU is the
default; `--device cuda` requires a CUDA-enabled PyTorch installation and NVIDIA
hardware. MPS is detected but not supported by the executor. The local development
machine is an ARM Mac; no CUDA testing or GPU speedup is claimed.

```python
from helix import TinyTransformer, TorchExecutor, generate
executor = TorchExecutor(TinyTransformer.deterministic(seed=42))
result = generate(executor, [1, 10, 20], max_new_tokens=8)
print(result.output_token_ids)
```

Generation is single-request and recomputes the full prefix each step. It
validates prompt plus output budget against capacity (256 by default). EOS is
included in results. Only FP32 is currently supported.

Read [architecture](docs/architecture.md), [milestones](docs/milestones.md),
[design decisions](docs/design-decisions.md), [memory](docs/memory-management.md),
[scheduling](docs/scheduling.md) and [benchmarking](docs/benchmarking.md).
The project uses the MIT license. There is no production-readiness claim.
