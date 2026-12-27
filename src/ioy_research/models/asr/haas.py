"""Local Haas-ASR adapter. Import its runtime only when selected."""

import hashlib
import os
from importlib.metadata import version
from pathlib import Path


class Haas:
    def __init__(self, model, checkpoint, device="cuda", dtype="auto", chunk_frames=2, right_frames=8):
        import haas_asr
        import torch
        
        device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using Haas-ASR version {version('haas-asr')} on device {device} with dtype {dtype}")
        checkpoint = Path(checkpoint)
        with checkpoint.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        self.haas = haas_asr
        self.mode = "verbatim"
        self.chunk_frames = chunk_frames
        self.right_frames = right_frames
        precision = "auto" if dtype == "auto" else getattr(torch, dtype)
        
        self.model = haas_asr.load_model(str(checkpoint), device=device, dtype=precision)
        parameter = next(self.model.parameters())
        self.metadata = {
            "model": model,
            "checkpoint_sha256": digest,
            "haas_asr_version": version("haas-asr"),
            "torch_version": torch.__version__,
            "device": str(parameter.device),
            "dtype": str(parameter.dtype),
            "torch_threads": torch.get_num_threads(),
            "kda_backend": os.getenv("HAAS_KDA_BACKEND", "auto"),
            "transcription_mode": self.mode,
        }

    def transcribe_batch(self, audios, *, sample_rate, language):
        self._check_input(sample_rate, language)
        return self.haas.transcribe(self.model, audios, batch_size=len(audios), mode=self.mode)

    def start_stream(self, *, sample_rate, language):
        vocabulary = haas_asr.Vocabulary({
            "API": ["エーピーアイ"],
            "SaaS": ["サース"],
            "Docker": ["ドッカー"],
            "GitHub": ["ギットハブ"],
            "Frontend": ["フロントエンド"],
            "Backend": ["バックエンド"],
            "Streaming": ["ストリーミング"],
            "Fine-tuning": ["ファインチューニング"],
            "Latency": ["レイテンシ", "レイテンシー"],
            "Inference": ["インファレンス"],
            "LLM": ["エルエルエム"]
        })
        self._check_input(sample_rate, language)
        session = self.haas.StreamSession(
            self.model, chunk=self.chunk_frames, right=self.right_frames, mode=self.mode, vocabulary=vocabulary
        )
        return _HaasStream(session)

    @staticmethod
    def _check_input(rate, language):
        if rate != 16000 or language != "ja":
            raise ValueError("Haas-ja-v1.5 requires Japanese mono audio at 16 kHz")


class _HaasStream:
    def __init__(self, session):
        self.session = session

    def push(self, samples):
        self.session.push(samples)
        while self.session.ready():
            self.session.step()
            yield self.session.text, ""

    def finish(self):
        return self.session.flush(), ""
