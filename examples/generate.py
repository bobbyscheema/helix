from helix import TinyTransformer, TorchExecutor, generate

executor = TorchExecutor(TinyTransformer.deterministic(seed=42))
result = generate(executor, [1, 10, 20], max_new_tokens=8)
print(result)
