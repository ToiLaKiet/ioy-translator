"""Summarize the Japanese–Vietnamese FLEURS and FLORES-200 releases."""

import io
import json
import tarfile
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median, quantiles

import matplotlib
import pyarrow.parquet as pq
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "results" / "dataset-eda"
LANGUAGES = {"ja_jp": "jpn_Jpan", "vi_vn": "vie_Latn"}
FLEURS_SPLITS = ("train", "validation", "test")
FLORES_SPLITS = ("dev", "devtest")


def normalize(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


def distribution(values):
    if not values:
        return {}
    return {
        "min": round(min(values), 3),
        "p50": round(median(values), 3),
        "p95": round(quantiles(values, n=100, method="inclusive")[94], 3)
        if len(values) > 1 else round(values[0], 3),
        "max": round(max(values), 3),
    }


def read_flores():
    lookup = {lang: defaultdict(set) for lang in LANGUAGES}
    lengths = {lang: {} for lang in LANGUAGES}
    report = {}
    archive_path = RAW / "flores200" / "flores200_dataset.tar.gz"
    with tarfile.open(archive_path, "r:gz") as archive:
        for split in FLORES_SPLITS:
            texts = {}
            for lang, code in LANGUAGES.items():
                path = f"./flores200_dataset/{split}/{code}.{split}"
                with archive.extractfile(path) as file:
                    texts[lang] = file.read().decode("utf-8").splitlines()
                lengths[lang][split] = [len(normalize(text)) for text in texts[lang]]

            pairs = list(zip(*texts.values(), strict=True))
            normalized_pairs = [tuple(map(normalize, pair)) for pair in pairs]
            report[split] = {
                "pairs": len(pairs),
                "empty_pairs": sum(not all(pair) for pair in normalized_pairs),
                "duplicate_pairs": len(pairs) - len(set(normalized_pairs)),
                "text_chars": {
                    lang: distribution(lengths[lang][split]) for lang in LANGUAGES
                },
            }
            for lang, lines in texts.items():
                for index, text in enumerate(lines, start=1):
                    if key := normalize(text):
                        lookup[lang][key].add((split, index))
    return report, lookup, lengths


def read_fleurs(lang, split, lookup):
    path = RAW / "fleurs" / lang / f"{split}.parquet"
    parquet = pq.ParquetFile(path)
    columns = ["id", "path", "audio", "raw_transcription", "num_samples", "gender"]
    texts = defaultdict(set)
    durations = []
    text_lengths = []
    sample_rates = Counter()
    channels = Counter()
    genders = Counter()
    paths = set()
    empty_text = invalid_audio = sample_count_mismatches = 0
    for batch in parquet.iter_batches(batch_size=16, columns=columns):
        for row in batch.to_pylist():
            path = row["path"]
            if path:
                paths.add(path)
            if row["gender"] is not None:
                genders[int(row["gender"])] += 1
            text = normalize(row["raw_transcription"] or "")
            texts[row["id"]].add(text)
            text_lengths.append(len(text))
            empty_text += not text

            try:
                audio = (row["audio"] or {}).get("bytes") or b""
                with sf.SoundFile(io.BytesIO(audio)) as wav:
                    frames, rate, channel_count = wav.frames, wav.samplerate, wav.channels
                    decoded = wav.read(dtype="float32")
                    if not frames or len(decoded) != frames:
                        raise ValueError("Empty or truncated audio")
            except (ValueError, sf.LibsndfileError):
                invalid_audio += 1
                continue
            sample_rates[rate] += 1
            channels[channel_count] += 1
            sample_count_mismatches += frames != row["num_samples"]
            durations.append(frames / rate)

    references = {}
    for sentence_id, variants in texts.items():
        if len(variants) == 1:
            reference_rows = lookup.get(next(iter(variants)), ())
            if len(reference_rows) == 1:
                references[sentence_id] = next(iter(reference_rows))

    report = {
        "clips": parquet.metadata.num_rows,
        "sentence_ids": len(texts),
        "unique_audio_paths": len(paths),
        "empty_text": empty_text,
        "ids_with_text_conflicts": sum(len(variants) > 1 for variants in texts.values()),
        "invalid_audio": invalid_audio,
        "sample_count_mismatches": sample_count_mismatches,
        "sample_rates_hz": dict(sample_rates),
        "channels": dict(channels),
        "gender_class_counts": dict(genders),
        "hours": round(sum(durations) / 3600, 3),
        "clip_seconds": distribution(durations),
        "text_chars": distribution(text_lengths),
        "ids_linked_to_flores": len(references),
    }
    return report, set(texts), references, durations


def save_plot(fleurs_durations, flores_lengths):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for index, (lang, label) in enumerate(zip(LANGUAGES, ("Japanese", "Vietnamese"))):
        audio_axis, text_axis = axes[:, index]
        audio_axis.hist(
            list(fleurs_durations[lang].values()), bins=24, histtype="step",
            density=True, label=FLEURS_SPLITS,
        )
        audio_axis.set(title=f"FLEURS · {label}", xlabel="Clip duration (s)", ylabel="Density")
        audio_axis.legend()
        text_axis.hist(
            list(flores_lengths[lang].values()), bins=24, histtype="step",
            density=True, label=FLORES_SPLITS,
        )
        text_axis.set(title=f"FLORES-200 · {label}", xlabel="Normalized characters", ylabel="Density")
        text_axis.legend()
    fig.savefig(OUTPUT / "distributions.png", dpi=160)
    plt.close(fig)


def main():
    flores, lookup, flores_lengths = read_flores()
    fleurs = {lang: {} for lang in LANGUAGES}
    ids = {lang: {} for lang in LANGUAGES}
    refs = {lang: {} for lang in LANGUAGES}
    durations = {lang: {} for lang in LANGUAGES}
    for lang in LANGUAGES:
        for split in FLEURS_SPLITS:
            (
                fleurs[lang][split], ids[lang][split], refs[lang][split], durations[lang][split]
            ) = read_fleurs(lang, split, lookup[lang])
            print(f"FLEURS {lang}/{split}: {len(durations[lang][split])} decoded clips", flush=True)

    ja, vi = LANGUAGES
    alignment = {}
    for split in FLEURS_SPLITS:
        shared = ids[ja][split] & ids[vi][split]
        comparable = shared & refs[ja][split].keys() & refs[vi][split].keys()
        verified = {key for key in comparable if refs[ja][split][key] == refs[vi][split][key]}
        alignment[split] = {
            "shared_ids": len(shared),
            "verified_ids": len(verified),
            "conflicting_ids": len(comparable - verified),
            "unverified_ids": len(shared - comparable),
            "ja_only_ids": len(ids[ja][split] - shared),
            "vi_only_ids": len(ids[vi][split] - shared),
        }
    all_ids = {split: set.union(*(ids[lang][split] for lang in LANGUAGES)) for split in FLEURS_SPLITS}
    split_overlap = {
        f"{left}/{right}": len(all_ids[left] & all_ids[right])
        for left, right in combinations(FLEURS_SPLITS, 2)
    }
    flores_overlap = {
        split: dict(Counter(
            ref_split for ref_split, _ in set.union(
                *(set(refs[lang][split].values()) for lang in LANGUAGES)
            )
        ))
        for split in FLEURS_SPLITS
    }
    report = {
        "fleurs": fleurs,
        "flores200": flores,
        "fleurs_alignment": alignment,
        "fleurs_cross_split_id_overlap": split_overlap,
        "fleurs_split_overlap_with_flores": flores_overlap,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    save_plot(durations, flores_lengths)
    print(OUTPUT)


if __name__ == "__main__":
    main()
