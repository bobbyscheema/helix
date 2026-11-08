"""Terminal interface; model/cache ownership stays inside the engine."""
import argparse
from dataclasses import asdict
import json
import sys
import torch
from helix.engine.generation import generate
from helix.models.pretrained import DEFAULT_MODEL, DEFAULT_REVISION, load_pretrained


class TextStreamer:
    """Delay incomplete UTF-8 byte tokens; never print temporary replacement glyphs."""
    def __init__(self, decode, stream=None):
        self.decode = decode
        self.stream = stream if stream is not None else sys.stdout
        self.tokens = []
        self.printed = ''

    def __call__(self, token):
        self.tokens.append(token)
        self._emit(final=False)

    def _emit(self, final):
        text = self.decode(self.tokens)
        safe = text if final else text.split('\ufffd', 1)[0]
        if safe.startswith(self.printed):
            self.stream.write(safe[len(self.printed):])
            self.stream.flush()
            self.printed = safe

    def finish(self):
        self._emit(final=True)
        self.stream.write('\n')
        self.stream.flush()


def print_metrics(result):
    metrics = result.metrics
    ttft = 'n/a' if metrics.time_to_first_token_seconds is None else f'{metrics.time_to_first_token_seconds * 1000:.1f} ms'
    decode = 'n/a' if metrics.decode_tokens_per_second is None else f'{metrics.decode_tokens_per_second:.1f} tok/s'
    memory = metrics.memory
    allocated = memory.get('device_allocated_bytes')
    device_memory = f', device tensors {allocated / 2**20:.1f} MiB' if allocated is not None else ''
    print(f'[{len(result.output_token_ids)} tokens, {metrics.output_tokens_per_second:.1f} tok/s total, '
          f'decode {decode}, TTFT {ttft}, KV {metrics.cache_bytes / 2**20:.1f} MiB{device_memory}, '
          f'process peak RSS {memory["process_peak_rss_bytes"] / 2**20:.1f} MiB]', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description='HELIX Qwen2.5 pretrained chat (own model execution)')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Hugging Face ID or local checkpoint directory')
    parser.add_argument('--revision', default=DEFAULT_REVISION)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--dtype', choices=['float32', 'float16'])
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--context-limit', type=int, default=8192, help='operational token cap including output budget')
    parser.add_argument('--system', default='You are a helpful assistant.')
    parser.add_argument('--prompt', help='generate one response and exit')
    parser.add_argument('--no-cache', action='store_true', help='full-prefix comparison path')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--json', action='store_true', help='JSON output for one-shot --prompt')
    args = parser.parse_args()
    if args.max_new_tokens < 0 or args.context_limit <= 0:
        parser.error('output budget must be nonnegative and context limit positive')
    if args.json and args.prompt is None:
        parser.error('--json requires --prompt')
    try:
        engine = load_pretrained(args.model, revision=args.revision, device=args.device,
            dtype=getattr(torch, args.dtype) if args.dtype else None, local_files_only=args.local_files_only)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'Failed to load model: {exc}\n')
    print(f'HELIX {args.model} | {engine.executor.device} | {engine.executor.dtype} | revision {engine.revision}', file=sys.stderr)
    messages = [{'role': 'system', 'content': args.system}]

    def respond(text):
        candidate = messages + [{'role': 'user', 'content': text}]
        ids = engine.encode_chat(candidate)
        limit = min(args.context_limit, engine.executor.config.max_seq_len)
        if len(ids) + args.max_new_tokens > limit:
            raise ValueError(f'conversation plus output budget exceeds {limit} tokens; use /reset or reduce the budget')
        streamer = TextStreamer(engine.decode) if not args.json else None
        result = generate(engine.executor, ids, args.max_new_tokens, engine.eos_token_ids,
                          use_cache=not args.no_cache, on_token=streamer)
        answer = engine.decode(result.output_token_ids)
        if streamer:
            streamer.finish()
        else:
            print(json.dumps({'text': answer, 'output_token_ids': result.output_token_ids,
                'finish_reason': result.finish_reason, 'metrics': asdict(result.metrics)}, ensure_ascii=False))
        print_metrics(result)
        messages[:] = candidate + [{'role': 'assistant', 'content': answer}]

    if args.prompt is not None:
        try:
            respond(args.prompt)
        except (ValueError, RuntimeError) as exc:
            parser.exit(1, f'Generation failed: {exc}\n')
        return
    print('Enter a message. Commands: /reset, /exit. Ctrl-C interrupts a response.', file=sys.stderr)
    while True:
        try:
            text = input('You> ').strip()
            if text in ('/exit', '/quit'):
                break
            if text == '/reset':
                del messages[1:]
                print('Conversation reset.', file=sys.stderr)
                continue
            if not text:
                continue
            print('HELIX> ', end='', flush=True)
            respond(text)
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print('\nInterrupted. Conversation kept through the last completed turn.', file=sys.stderr)
        except (ValueError, RuntimeError) as exc:
            print(f'Generation failed: {exc}', file=sys.stderr)


if __name__ == '__main__':
    main()
