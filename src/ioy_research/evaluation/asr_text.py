"""Text normalization shared by ASR references and hypotheses."""

import unicodedata


def normalize_asr_text(text: str) -> str:
    """Normalize case, spacing and punctuation while preserving accents and numbers."""
    text = unicodedata.normalize("NFC", text.casefold())
    normalized = []
    for index, char in enumerate(text):
        if not unicodedata.category(char).startswith("P"):
            normalized.append(char)
            continue

        previous = text[index - 1] if index else ""
        following = text[index + 1:index + 2]
        numeric_separator = char in ".,/:．，／：-－" and previous.isdecimal() and following.isdecimal()
        numeric_sign = char in "-－" and not previous.isalnum() and following.isdecimal()
        word_connector = char in "-'’" and previous.isalpha() and following.isalpha()
        if numeric_separator or numeric_sign or word_connector or char in "%％‰":
            normalized.append(char)
        else:
            normalized.append(" ")

    return " ".join("".join(normalized).split())
