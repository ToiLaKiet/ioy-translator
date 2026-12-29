"""Score Japanese-matrix utterances that switch between Japanese and English."""

import re
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from fugashi import GenericTagger
from jiwer import process_characters, process_words
from unidic_lite import DICDIR

from .asr_metrics import _edit_counts
from .asr_text import normalize_asr_text

# Preserve English contractions, hyphenated words and embedded digits as units.
ENGLISH_WORD = re.compile(r"[a-z][a-z0-9]*(?:[-'’][a-z0-9]+)*")
LABSE = "sentence-transformers/LaBSE"
ALPHA = 0.5


def _words(text, tagger):
    tokens = []
    cursor = 0
    for match in ENGLISH_WORD.finditer(text):
        tokens.extend(word.surface for word in tagger(text[cursor:match.start()]))
        tokens.append(match.group())
        cursor = match.end()
    tokens.extend(word.surface for word in tagger(text[cursor:]))
    return " ".join(tokens)


def score_ja_en(references, predictions, labse_revision=None):
    if not references or references.keys() != predictions.keys():
        raise ValueError("Predictions must contain exactly one row per selected reference")

    options = f'-r "{Path(DICDIR) / "mecabrc"}" -d "{DICDIR}"'
    tagger = GenericTagger(options)
    ids = list(references)
    reference_texts = [references[key]["reference"] for key in ids]
    hypothesis_texts = [predictions[key]["hypothesis"] for key in ids]
    gold = [normalize_asr_text(text) for text in reference_texts]
    hyp = [normalize_asr_text(text) for text in hypothesis_texts]
    if not all(gold):
        raise ValueError("References must contain text after normalization")
    characters = ([text.replace(" ", "") for text in gold], [text.replace(" ", "") for text in hyp])
    words = ([_words(text, tagger) for text in gold], [_words(text, tagger) for text in hyp])
    cer = process_characters(*characters)
    wer = process_words(*words)
    utterances = [
        {
            "sample_id": key,
            "cer": process_characters(ref_chars, hyp_chars).cer,
            "wer": process_words(ref_words, hyp_words).wer,
        }
        for key, ref_chars, hyp_chars, ref_words, hyp_words in zip(ids, *characters, *words, strict=True)
    ]
    metrics = {
        "track": "ja-en",
        "clips": len(ids),
        "cer": cer.cer,
        "wer": wer.wer,
        "edit_counts": {"cer": _edit_counts(cer), "wer": _edit_counts(wer)},
        "versions": {package: version(package) for package in ("jiwer", "fugashi", "unidic-lite")},
    }
    if labse_revision is not None:
        if not re.fullmatch(r"[a-f0-9]{40}", labse_revision):
            raise ValueError("Use a full LaBSE commit SHA")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(LABSE, revision=labse_revision)
        ref_embeddings = model.encode(reference_texts, normalize_embeddings=True)
        hyp_embeddings = model.encode(hypothesis_texts, normalize_embeddings=True)
        similarities = (ref_embeddings * hyp_embeddings).sum(axis=1).clip(-1.0, 1.0)
        for row, similarity in zip(utterances, similarities, strict=True):
            row["saer"] = (1 - ALPHA) * (1 - float(similarity)) + ALPHA * row["cer"]
        metrics["saer"] = {
            "mean": mean(row["saer"] for row in utterances),
            "alpha": ALPHA,
            "model": LABSE,
            "revision": labse_revision,
            "sentence_transformers_version": version("sentence-transformers"),
        }
    return metrics, utterances
