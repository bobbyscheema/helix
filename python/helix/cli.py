import argparse
import json
from helix import ModelConfig, TinyTransformer, TorchExecutor, generate
from helix.models.tokenizer import ByteTokenizer


def main():
    parser = argparse.ArgumentParser(description='HELIX tiny random-weight inference demo (not meaningful text)')
    parser.add_argument('--prompt', default='Hello HELIX')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    tokenizer = ByteTokenizer()
    executor = TorchExecutor(TinyTransformer.deterministic(ModelConfig(), args.seed), args.device)
    try:
        result = generate(executor, tokenizer.encode(args.prompt), args.max_new_tokens, tokenizer.eos_token_id)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({'model': 'tiny-random', 'device': str(executor.device),
                      'prompt': args.prompt, 'output_token_ids': result.output_token_ids,
                      'output_text': tokenizer.decode(result.output_token_ids),
                      'finish_reason': result.finish_reason}, ensure_ascii=True))


if __name__ == '__main__':
    main()
