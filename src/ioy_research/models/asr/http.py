"""ASR over a multipart HTTP transcription endpoint."""

import io
import os
from urllib.parse import urlsplit


class HttpASR:
    def __init__(
        self, url, form=None, file_field="file", response_field="text",
        language_field=None, token_env=None, timeout_seconds=120,
    ):
        import httpx

        address = urlsplit(url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.username or address.password:
            raise ValueError("Set a complete HTTP endpoint URL and pass credentials via token_env")
        headers = {"Authorization": f"Bearer {os.environ[token_env]}"} if token_env else {}
        self.url = url
        self.form = dict(form or {})
        self.file_field = file_field
        self.response_field = response_field.split(".")
        self.language_field = language_field
        self.client = httpx.Client(headers=headers, timeout=timeout_seconds)
        self.metadata = {"httpx_version": httpx.__version__, "audio_encoding": "wav/pcm_s16le"}

    def transcribe_batch(self, audios, *, sample_rate, language):
        import soundfile

        form = self.form.copy()
        if self.language_field:
            form[self.language_field] = language
        texts = []
        for audio in audios:
            with io.BytesIO() as wav:
                soundfile.write(wav, audio, sample_rate, format="WAV", subtype="PCM_16")
                response = self.client.post(
                    self.url, data=form, files={self.file_field: ("clip.wav", wav.getvalue(), "audio/wav")}
                )
            response.raise_for_status()
            text = response.json()
            for part in self.response_field:
                text = text[part]
            if not isinstance(text, str):
                raise ValueError("The configured ASR response field must contain a string")
            texts.append(text)
        return texts

    def close(self):
        self.client.close()
