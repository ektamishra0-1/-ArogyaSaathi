"""Small async client for Sarvam Saaras v4 and Bulbul v4 Flash."""

from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass

import httpx

SARVAM_API_BASE = "https://api.sarvam.ai"
SUPPORTED_LANGUAGES = {"hi-IN": "hi", "en-IN": "en", "mr-IN": "mr"}
TTS_SPEAKERS = {
    "hi-IN": "roopa_hi_companion",
    "en-IN": "simran_en_customer",
    "mr-IN": "ishita_mr_conversational",
}
MAX_AUDIO_BYTES = 15 * 1024 * 1024
MAX_TTS_CHARACTERS = 2500


class SarvamError(Exception):
    """Safe upstream error suitable for returning to an API caller."""


@dataclass(frozen=True)
class Transcription:
    transcript: str
    language: str
    confidence: float | None = None


class SarvamService:
    def __init__(self, api_key: str | None = None, *, client_factory=httpx.AsyncClient):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY")
        self.client_factory = client_factory

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise SarvamError("Voice services are not configured. Set SARVAM_API_KEY on the backend.")
        return {"api-subscription-key": self.api_key}

    async def transcribe(self, audio: bytes, filename: str, content_type: str, language_code: str) -> Transcription:
        if not audio:
            raise ValueError("The audio recording is empty.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise ValueError("The audio file exceeds the 15 MB upload limit.")
        if language_code != "unknown" and language_code not in SUPPORTED_LANGUAGES:
            raise ValueError("Choose Auto detect, Hindi, English, or Marathi.")
        data = {"model": "saaras:v4", "mode": "transcribe", "language_code": language_code}
        try:
            async with self.client_factory(timeout=60.0) as client:
                response = await client.post(
                    f"{SARVAM_API_BASE}/speech-to-text",
                    headers=self._headers(),
                    data=data,
                    files={"file": (filename, audio, content_type)},
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as exc:
            raise SarvamError("Speech recognition timed out. Please try again.") from exc
        except httpx.HTTPStatusError as exc:
            raise SarvamError("Speech recognition is temporarily unavailable. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise SarvamError("Could not connect to speech recognition. Please try again.") from exc
        transcript = str(payload.get("transcript") or "").strip()
        if not transcript:
            raise ValueError("No speech was detected. Please record again.")
        detected = payload.get("language_code")
        language = SUPPORTED_LANGUAGES.get(str(detected), "")
        if not language:
            raise ValueError("The recording language could not be identified as Hindi, English, or Marathi.")
        if language_code != "unknown" and language != SUPPORTED_LANGUAGES[language_code]:
            raise ValueError("The recording does not appear to be in the selected language. Try Auto detect.")
        probability = payload.get("language_probability")
        confidence = float(probability) if probability is not None else None
        return Transcription(transcript, language, confidence)

    async def synthesize(self, text: str, language: str) -> bytes:
        if not text.strip():
            raise ValueError("Text to speak cannot be empty.")
        language_code = {"en": "en-IN", "hi": "hi-IN", "mr": "mr-IN"}.get(language)
        if language_code is None:
            raise ValueError("Choose Hindi, English, or Marathi.")
        chunks = self._split_text(text)
        audio_chunks: list[bytes] = []
        for chunk in chunks:
            body = {
                "text": chunk,
                "model": "bulbul:v4-flash",
                "language_code": language_code,
                "speaker": TTS_SPEAKERS[language_code],
                "output_audio_codec": "mp3",
            }
            try:
                async with self.client_factory(timeout=45.0) as client:
                    response = await client.post(
                        f"{SARVAM_API_BASE}/text-to-speech",
                        headers={**self._headers(), "content-type": "application/json"},
                        json=body,
                    )
                    response.raise_for_status()
                    payload = response.json()
            except httpx.TimeoutException as exc:
                raise SarvamError("Speech generation timed out. Please try again.") from exc
            except httpx.HTTPStatusError as exc:
                raise SarvamError("Speech generation is temporarily unavailable. Please try again.") from exc
            except httpx.HTTPError as exc:
                raise SarvamError("Could not connect to speech generation. Please try again.") from exc
            audios = payload.get("audios") or []
            if not audios:
                raise SarvamError("Speech generation returned no audio. Please try again.")
            try:
                audio_chunks.append(base64.b64decode(audios[0], validate=True))
            except (ValueError, TypeError) as exc:
                raise SarvamError("Speech generation returned invalid audio. Please try again.") from exc
        return b"".join(audio_chunks)

    @staticmethod
    def _split_text(text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?।॥])\s+", text.strip())
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            while len(sentence) > MAX_TTS_CHARACTERS:
                boundary = sentence.rfind(" ", 0, MAX_TTS_CHARACTERS + 1)
                boundary = boundary if boundary > 0 else MAX_TTS_CHARACTERS
                part, sentence = sentence[:boundary].strip(), sentence[boundary:].strip()
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(part)
            candidate = f"{current} {sentence}".strip()
            if len(candidate) > MAX_TTS_CHARACTERS and current:
                chunks.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks
