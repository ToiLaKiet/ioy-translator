"""Corpus error rates and word accuracy for E01."""

from collections import defaultdict
from pathlib import Path

from fugashi import GenericTagger
from jiwer import process_characters, process_words
from underthesea import word_tokenize
from unidic_lite import DICDIR

from .asr_text import normalize_asr_text


def _vietnamese_words(text):
    return word_tokenize(text, format="text", use_token_normalize=False) if text else ""


def _edit_counts(score):
    return {
        "reference_units": score.hits + score.substitutions + score.deletions,
        "substitutions": score.substitutions,
        "deletions": score.deletions,
        "insertions": score.insertions,
    }


def score_asr(references, predictions):
    if not references or predictions.keys() != references.keys():
        raise ValueError("Predictions must contain exactly one row per selected reference")

    hypotheses = {sample_id: normalize_asr_text(text) for sample_id, text in predictions.items()}
    groups = defaultdict(list)
    for sample_id, (subset, reference) in references.items():
        if not (normalized := normalize_asr_text(reference)):
            raise ValueError(f"Empty reference for {sample_id}")
        groups[subset].append((normalized, hypotheses[sample_id]))

    results = {}
    for subset, pairs in sorted(groups.items()):
        reference_texts, hypothesis_texts = zip(*pairs, strict=True)
        if subset == "ja_jp":
            mecabrc = Path(DICDIR) / "mecabrc"
            tagger = GenericTagger(f'-r "{mecabrc}" -d "{DICDIR}"')

            def tokenize(text):
                return " ".join(word.surface for word in tagger(text))

        elif subset == "vi_vn":
            tokenize = _vietnamese_words
        else:
            raise ValueError(f"Unsupported FLEURS subset: {subset}")
        cer = process_characters(
            [text.replace(" ", "") for text in reference_texts],
            [text.replace(" ", "") for text in hypothesis_texts],
        )
        wer = process_words(
            [tokenize(text) for text in reference_texts],
            [tokenize(text) for text in hypothesis_texts],
        )
        edit_counts = {"cer": _edit_counts(cer), "wer": _edit_counts(wer)}
        results[subset] = {
            "cer": cer.cer,
            "wer": wer.wer,
            "word_accuracy": 1 - wer.wer,
            "clips": len(pairs),
            "edit_counts": edit_counts,
        }
    return {"text_quality": results}
