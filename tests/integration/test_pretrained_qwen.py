"""Explicit full-checkpoint validation; normal pytest remains offline and lightweight."""
import os
import pytest
import torch

pytestmark = [pytest.mark.pretrained,
    pytest.mark.skipif(os.environ.get('HELIX_TEST_PRETRAINED') != '1',
                       reason='set HELIX_TEST_PRETRAINED=1 to validate downloaded weights')]


@pytest.fixture(scope='module')
def engines():
    pytest.importorskip('transformers')
    from transformers import Qwen2ForCausalLM
    from helix.models.pretrained import load_pretrained
    own = load_pretrained(device='cpu', dtype=torch.float32, local_files_only=True)
    reference = Qwen2ForCausalLM.from_pretrained(own.model_path,
        dtype=torch.float32, attn_implementation='eager', local_files_only=True).eval()
    return own, reference


@pytest.mark.parametrize('question', [
    'What is the capital of France? Answer in one sentence.',
    'What is 2 + 2? Answer briefly.',
    '用中文说你好。',
])
@torch.inference_mode()
def test_checkpoint_logits_and_greedy(engines, question):
    from helix import generate
    own, reference = engines
    prompt = own.encode_chat([{'role': 'system', 'content': 'You are a helpful assistant.'},
                             {'role': 'user', 'content': question}])
    ids = torch.tensor([prompt])
    expected_logits = reference(ids, use_cache=False).logits
    actual = own.executor.logits(ids)
    torch.testing.assert_close(actual, expected_logits, rtol=2e-4, atol=2e-4)
    cache = None
    expected = []
    current = ids
    for _ in range(16):
        result = reference(current, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        token = int(result.logits[0, -1].argmax())
        expected.append(token)
        if token in own.eos_token_ids:
            break
        current = torch.tensor([[token]])
    actual = generate(own.executor, prompt, 16, own.eos_token_ids)
    assert actual.output_token_ids == tuple(expected)


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
@torch.inference_mode()
def test_checkpoint_mps_fp16_matches_reference(engines):
    from transformers import Qwen2ForCausalLM
    from helix import generate
    from helix.models.pretrained import load_pretrained
    cpu, reference = engines
    own = load_pretrained(device='mps', dtype=torch.float16, local_files_only=True)
    # Load at the target dtype before moving devices. Casting an already built
    # FP32 model to FP16 also truncates its RoPE frequency buffers, unlike normal
    # from_pretrained(dtype=...) construction, and is not a valid reference.
    half_reference = Qwen2ForCausalLM.from_pretrained(own.model_path,
        dtype=torch.float16, attn_implementation='sdpa', local_files_only=True).to('mps').eval()
    prompts = ['What is the capital of France? Answer in one sentence.',
               'What is 2 + 2? Answer briefly.']
    for question in prompts:
        prompt = own.encode_chat([{'role': 'system', 'content': 'You are a helpful assistant.'},
                                 {'role': 'user', 'content': question}])
        ids = torch.tensor([prompt])
        expected_logits = half_reference(ids.to('mps'), use_cache=False).logits.float().cpu()
        actual_logits = own.executor.logits(ids).cpu()
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-3, atol=1e-3)
        expected = generate(cpu.executor, prompt, 16, cpu.eos_token_ids)
        actual = generate(own.executor, prompt, 16, own.eos_token_ids)
        uncached = generate(own.executor, prompt, 16, own.eos_token_ids, use_cache=False)
        assert actual.output_token_ids == expected.output_token_ids
        assert actual.output_token_ids == uncached.output_token_ids
