import io
from helix.chat import TextStreamer
from helix.models.tokenizer import ByteTokenizer


def test_streamer_waits_for_utf8_completion():
    tokenizer = ByteTokenizer()
    stream = io.StringIO()
    streamer = TextStreamer(tokenizer.decode, stream)
    tokens = tokenizer.encode('Hi 🚀')[1:]
    for token in tokens[:-1]:
        streamer(token)
    assert stream.getvalue() == 'Hi '
    streamer(tokens[-1])
    streamer.finish()
    assert stream.getvalue() == 'Hi 🚀\n'
