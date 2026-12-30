"""Local Haas-ASR adapter. Import its runtime only when selected."""

import csv
import hashlib
import os
import re
from importlib.metadata import version
from pathlib import Path


def _load_vocabulary() -> dict[str, list[str]]:
    """Combine the existing bias terms with the bundled Mercari headwords."""
    words = {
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
        "LLM": ["エルエルエム"],
    }
    # Mercari, Inc. Engineer Vocabulary List, CC BY 4.0 (see dictionaries/LICENSE).
    # https://github.com/mercari/engineer-vocabulary-list/tree/master/csv
    for path in sorted(Path(__file__).with_name("dictionaries").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.reader(source)
            next(rows, None)  # Header
            for row in rows:
                if row:
                    # The first column is Japanese. Brackets and parentheses are study notes.
                    term = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", row[0].partition("※")[0]).strip()
                    if term:
                        words.setdefault(term, [])
    return words


class Haas:
    def __init__(
        self, model, checkpoint, device="cuda", dtype="auto", chunk_frames=2, right_frames=8,
        decoder_cuda_graphs=None,
    ):
        import haas_asr
        import torch

        device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using Haas-ASR version {version('haas-asr')} on device {device} with dtype {dtype}")
        checkpoint = Path(checkpoint)
        with checkpoint.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        self.haas = haas_asr
        self.mode = "verbatim"
        self._vocabulary = None
        self.chunk_frames = chunk_frames
        self.right_frames = right_frames
        precision = "auto" if dtype == "auto" else getattr(torch, dtype)

        self.model = haas_asr.load_model(str(checkpoint), device=device, dtype=precision)
        if decoder_cuda_graphs is not None:
            from copy import deepcopy

            from omegaconf import open_dict

            decoding = deepcopy(self.model.cfg.decoding)
            with open_dict(decoding.greedy):
                decoding.greedy.use_cuda_graph_decoder = decoder_cuda_graphs
            self.model.change_decoding_strategy(decoding)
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
            "decoder_cuda_graphs_override": decoder_cuda_graphs,
        }

    def transcribe_batch(self, audios, *, sample_rate, language):
        self._check_input(sample_rate, language)
        return self.haas.transcribe(self.model, audios, batch_size=len(audios), mode=self.mode)

    def start_stream(self, *, sample_rate, language, vocabulary_bias=True):
        self._check_input(sample_rate, language)
        if vocabulary_bias and self._vocabulary is None:
            self._vocabulary = self.haas.Vocabulary(_load_vocabulary())
        session = self.haas.StreamSession(
            self.model, chunk=self.chunk_frames, right=self.right_frames, mode=self.mode,
            vocabulary=self._vocabulary if vocabulary_bias else None,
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
