import json
import subprocess
import sys
import pytest
import torch
from helix import TorchExecutor, generate
from helix.reference.transformer import forward_reference
from helix.models.tokenizer import ByteTokenizer


def test_greedy_generation_matches_reference(model):
    prompt = [1, 5, 8]
    expected, ids = [], torch.tensor([prompt])
    with torch.inference_mode():
        for _ in range(8):
            token = int(forward_reference(model, ids)[0, -1].argmax())
            expected.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], 1)
    executor = TorchExecutor(model)
    result = generate(executor, prompt, 8)
    assert result.output_token_ids == tuple(expected)
    assert result.prompt_token_ids == tuple(prompt)
    assert result.finish_reason == 'length'
    assert result == generate(executor, prompt, 8)
    assert not executor.logits(torch.tensor([prompt])).requires_grad


def test_eos_includes_final_token_and_stops(model):
    executor = TorchExecutor(model)
    eos = generate(executor, [1, 2], 1).output_token_ids[0]
    result = generate(executor, [1, 2], 10, eos)
    assert result.output_token_ids == (eos,)
    assert result.finish_reason == 'eos'


def test_zero_budget_and_exact_context(model):
    executor = TorchExecutor(model)
    assert generate(executor, [1] * 32, 0).output_token_ids == ()
    assert len(generate(executor, [1] * 31, 1).output_token_ids) == 1


@pytest.mark.parametrize('prompt,budget,eos', [([], 2, None), ([31], 2, None),
    ([True], 2, None), ([1], -1, None), ([1], 32, None), ([1], 2, 31),
    ([1], 1.5, None), ([1], 1, True)])
def test_generation_validation(model, prompt, budget, eos):
    with pytest.raises(ValueError):
        generate(TorchExecutor(model), prompt, budget, eos)


def test_byte_tokenizer_roundtrip():
    tokenizer = ByteTokenizer()
    text = 'Hello GPU λ 🚀'
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_cli():
    result = subprocess.run([sys.executable, '-m', 'helix.cli', '--prompt', 'hi',
                             '--max-new-tokens', '3'], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    assert data['device'] == 'cpu'
    assert len(data['output_token_ids']) <= 3
    assert data['model'] == 'tiny-random'


def test_cuda_unavailable_is_explicit(model):
    if torch.cuda.is_available():
        pytest.skip('CUDA is available')
    with pytest.raises(RuntimeError, match='no CUDA device'):
        TorchExecutor(model, 'cuda')
