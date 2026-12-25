"""Corpus error rates and exact-match entity accuracy for E01."""

import re
from collections import Counter, defaultdict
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


def _entity_matches(text, mention, subset):
    pattern = re.escape(mention)
    if subset == "vi_vn":
        pattern = rf"(?<!\w){pattern}(?!\w)"
    if mention[0].isdecimal():
        pattern = rf"(?<!\d)(?<![+\-−])(?<!\d[.,．，]){pattern}"
    if mention[-1].isdecimal():
        pattern += r"(?!\d|[.,．，]\d)"
    return len(re.findall(pattern, text))


def _entity_accuracy(references, hypotheses, labels):
    totals = Counter()
    correct = Counter()
    for sample_id, entities in labels.items():
        subset, _ = references[sample_id]
        hypothesis = hypotheses[sample_id]
        used = Counter()
        if subset == "ja_jp":
            hypothesis = hypothesis.replace(" ", "")
        for entity in entities:
            kind = entity["type"]
            mention = normalize_asr_text(entity["text"])
            if subset == "ja_jp":
                mention = mention.replace(" ", "")
            if not mention:
                raise ValueError(f"Empty entity for {sample_id}")
            group = (subset, kind)
            totals[group] += 1
            used[mention] += 1
            correct[group] += used[mention] <= _entity_matches(hypothesis, mention, subset)

    def score(hits, total):
        return {"accuracy": hits / total if total else None, "correct": hits, "total": total}

    return {
        **score(correct.total(), totals.total()),
        "by_subset_and_type": {
            f"{subset}/{kind}": score(correct[subset, kind], total)
            for (subset, kind), total in sorted(totals.items())
        },
    }


def score_asr(references, predictions, labels):
    if not references or predictions.keys() != references.keys():
        raise ValueError("Predictions must contain exactly one row per selected reference")
    if labels.keys() - references.keys():
        raise ValueError("Entity labels contain IDs outside the selected references")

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
            "clips": len(pairs),
            "empty_hypotheses": hypothesis_texts.count(""),
            **edit_counts["cer" if subset == "ja_jp" else "wer"],
            "edit_counts": edit_counts,
        }
    return {"text_quality": results, "entity_accuracy": _entity_accuracy(references, hypotheses, labels)}
