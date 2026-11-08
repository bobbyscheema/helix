"""UTF-8 byte tokenizer for mechanics demonstrations, not pretrained checkpoints."""
class ByteTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 259

    def encode(self, text):
        return [self.bos_token_id] + [b + 3 for b in text.encode('utf-8')]

    def decode(self, tokens):
        return bytes(t - 3 for t in tokens if 3 <= t < 259).decode('utf-8', errors='replace')
