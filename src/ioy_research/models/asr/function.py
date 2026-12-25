"""Configure an existing Python transcription function as an E01 backend."""

from importlib import import_module


def _resolve(entrypoint):
    module, name = entrypoint.split(":", 1)
    return getattr(import_module(module), name)


class FunctionASR:
    def __init__(self, entrypoint=None, stream_entrypoint=None):
        if entrypoint is None and stream_entrypoint is None:
            raise ValueError("Set entrypoint or stream_entrypoint for the Python adapter")
        if entrypoint:
            self.transcribe = _resolve(entrypoint)
        else:
            self.transcribe_batch = None
        if stream_entrypoint:
            self.start_stream = _resolve(stream_entrypoint)
        else:
            self.start_stream = None

    def transcribe_batch(self, audios, *, sample_rate, language):
        return [self.transcribe(audio, sample_rate=sample_rate, language=language) for audio in audios]
