"""Offline Gipformer transducer from the published FP32 ONNX export."""

from importlib.metadata import version
from pathlib import Path


class Gipformer:
    def __init__(self, model, revision, num_threads=8):
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        files = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
        model_dir = Path(snapshot_download(model, revision=revision, allow_patterns=list(files)))
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.onnx"),
            decoder=str(model_dir / "decoder.onnx"),
            joiner=str(model_dir / "joiner.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            sample_rate=16000,
            feature_dim=80,
            provider="cpu",
            num_threads=num_threads,
            decoding_method="modified_beam_search",
            max_active_paths=4,
        )
        self.metadata = {
            "model": model,
            "revision": model_dir.name,
            "provider": "cpu",
            "num_threads": num_threads,
            "decoding_method": "modified_beam_search",
            "max_active_paths": 4,
            "sherpa_onnx_version": version("sherpa-onnx"),
        }

    def transcribe_batch(self, audios, *, sample_rate, language):
        if sample_rate != 16000 or language != "vi":
            raise ValueError("Gipformer requires Vietnamese mono audio at 16 kHz")
        streams = []
        for audio in audios:
            if audio.ndim != 1 or not len(audio):
                raise ValueError("Gipformer requires nonempty mono audio")
            stream = self.recognizer.create_stream()
            stream.accept_waveform(sample_rate, audio)
            streams.append(stream)
        self.recognizer.decode_streams(streams)
        return [stream.result.text for stream in streams]
