"""Corpus error rates and exact-match entity accuracy for E01."""

import re
from collections import Counter, defaultdict

from jiwer import process_characters, process_words
from underthesea import word_tokenize

from .asr_text import normalize_asr_text


def _vietnamese_words(text):
    return word_tokenize(text, format="text", use_token_normalize=False) if text else ""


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
            unit = "cer"
            score = process_characters(
                [text.replace(" ", "") for text in reference_texts],
                [text.replace(" ", "") for text in hypothesis_texts],
            )
        elif subset == "vi_vn":
            unit = "wer"
            score = process_words(
                [_vietnamese_words(text) for text in reference_texts],
                [_vietnamese_words(text) for text in hypothesis_texts],
            )
        else:
            raise ValueError(f"Unsupported FLEURS subset: {subset}")
        results[subset] = {
            unit: getattr(score, unit),
            "clips": len(pairs),
            "empty_hypotheses": hypothesis_texts.count(""),
            "reference_units": score.hits + score.substitutions + score.deletions,
            "substitutions": score.substitutions,
            "deletions": score.deletions,
            "insertions": score.insertions,
        }
    return {"text_quality": results, "entity_accuracy": _entity_accuracy(references, hypotheses, labels)}
