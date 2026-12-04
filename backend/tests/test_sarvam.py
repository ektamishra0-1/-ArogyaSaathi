"""Mocked Sarvam service and route coverage; no API key or network needed."""

from __future__ import annotations

import asyncio
import base64

import httpx
import pytest
from app.synthesis.sarvam import MAX_AUDIO_BYTES, SarvamError, SarvamService
from app.synthesis.service import HealthcareNavigationService
from app.synthesis.sarvam import Transcription


class FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self.payload = payload
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            request = httpx.Request("POST", "https://api.sarvam.ai/mock")
            response = httpx.Response(self.status, request=request)
            raise httpx.HTTPStatusError("failed", request=request, response=response)

    def json(self) -> dict:
        return self.payload


class FakeClient:
    def __init__(self, replies: list[FakeResponse]):
        self.replies = replies
        self.calls: list[dict] = []

    async def __aenter__(self) -> FakeClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def post(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.replies.pop(0)


@pytest.mark.parametrize(
    ("sarvam_code", "app_language"),
    [("hi-IN", "hi"), ("en-IN", "en"), ("mr-IN", "mr")],
)
def test_transcribes_supported_languages(sarvam_code: str, app_language: str) -> None:
    fake = FakeClient([FakeResponse({"transcript": "sample question", "language_code": sarvam_code, "language_probability": 0.94})])
    service = SarvamService("test-key", client_factory=lambda **_: fake)
    result = asyncio.run(service.transcribe(b"audio", "sample.webm", "audio/webm", "unknown"))
    assert result.language == app_language
    assert result.confidence == 0.94
    assert fake.calls[0]["data"] == {"model": "saaras:v4", "mode": "transcribe", "language_code": "unknown"}
    assert fake.calls[0]["headers"]["api-subscription-key"] == "test-key"


def test_manual_language_and_invalid_or_empty_audio() -> None:
    fake = FakeClient([
        FakeResponse({"transcript": "नमस्ते", "language_code": "hi-IN"}),
        FakeResponse({"transcript": "नमस्ते", "language_code": "hi-IN"}),
    ])
    service = SarvamService("key", client_factory=lambda **_: fake)
    assert asyncio.run(service.transcribe(b"audio", "a.webm", "audio/webm", "hi-IN")).language == "hi"
    with pytest.raises(ValueError, match="empty"):
        asyncio.run(service.transcribe(b"", "a.webm", "audio/webm", "unknown"))
    with pytest.raises(ValueError, match="15 MB"):
        asyncio.run(service.transcribe(b"x" * (MAX_AUDIO_BYTES + 1), "a.webm", "audio/webm", "unknown"))
    with pytest.raises(ValueError, match="selected language"):
        asyncio.run(service.transcribe(b"audio", "a.webm", "audio/webm", "mr-IN"))


@pytest.mark.parametrize(("language", "language_code"), [("hi", "hi-IN"), ("en", "en-IN"), ("mr", "mr-IN")])
def test_synthesizes_supported_languages(language: str, language_code: str) -> None:
    fake = FakeClient([FakeResponse({"audios": [base64.b64encode(b"mp3").decode()]})])
    service = SarvamService("test-key", client_factory=lambda **_: fake)
    assert asyncio.run(service.synthesize("A grounded answer.", language)) == b"mp3"
    body = fake.calls[0]["json"]
    assert body["language_code"] == language_code
    assert body["model"] == "bulbul:v4-flash"
    assert body["speaker"]
    assert body["output_audio_codec"] == "mp3"


def test_synthesis_splits_long_responses_at_sentence_boundaries() -> None:
    fake = FakeClient([FakeResponse({"audios": [base64.b64encode(b"chunk").decode()]}) for _ in range(8)])
    service = SarvamService("test-key", client_factory=lambda **_: fake)
    text = "First sentence. " + ("detail " * 400) + " Final sentence."
    audio = asyncio.run(service.synthesize(text, "en"))
    assert len(fake.calls) > 1 and audio == b"chunk" * len(fake.calls)
    assert all(len(call["json"]["text"]) <= 2500 for call in fake.calls)


def test_upstream_timeout_and_unsupported_language() -> None:
    class TimeoutClient(FakeClient):
        async def post(self, url: str, **kwargs: object) -> FakeResponse:
            raise httpx.ReadTimeout("timeout")

    timeout_service = SarvamService("key", client_factory=lambda **_: TimeoutClient([]))
    with pytest.raises(SarvamError, match="timed out"):
        asyncio.run(timeout_service.transcribe(b"audio", "a.webm", "audio/webm", "unknown"))

    failure = FakeClient([FakeResponse({}, status=500)])
    failure_service = SarvamService("key", client_factory=lambda **_: failure)
    with pytest.raises(SarvamError, match="temporarily unavailable"):
        asyncio.run(failure_service.transcribe(b"audio", "a.webm", "audio/webm", "unknown"))
    service = SarvamService("key", client_factory=lambda **_: FakeClient([]))
    with pytest.raises(ValueError, match="Hindi, English, or Marathi"):
        asyncio.run(service.synthesize("hello", "bn"))
    with pytest.raises(ValueError, match="empty"):
        asyncio.run(service.synthesize(" ", "en"))


def test_emergency_transcript_uses_existing_safety_pipeline() -> None:
    service = HealthcareNavigationService()
    result = service.navigate({
        "message": "I have severe crushing chest pain and cannot breathe",
        "language": "en",
    })
    assert result.is_emergency is True
    assert result.category == "emergency"
    assert result.citations == []


def test_voice_endpoints_validate_upload_and_preserve_chat_emergency_safety() -> None:
    """Exercise the HTTP handlers without loading the unrelated production PDF index."""
    import importlib

    from fastapi.testclient import TestClient

    original_factory = HealthcareNavigationService.__dict__["create_production_service"]
    HealthcareNavigationService.create_production_service = classmethod(lambda cls: cls())
    try:
        main_module = importlib.import_module("app.main")
    finally:
        HealthcareNavigationService.create_production_service = original_factory

    class StubSarvam:
        async def transcribe(self, *args: object) -> Transcription:
            return Transcription("I have severe crushing chest pain and cannot breathe", "en", 0.99)

        async def synthesize(self, *args: object) -> bytes:
            return b"mock-mp3"

    app = main_module.create_app(load_production_index=False)
    app.state.sarvam_service = StubSarvam()
    client = TestClient(app)
    bad_type = client.post("/api/v1/voice/transcribe", files={"audio": ("bad.txt", b"x", "text/plain")}, data={"duration_seconds": "1"})
    empty = client.post("/api/v1/voice/transcribe", files={"audio": ("a.webm", b"", "audio/webm")}, data={"duration_seconds": "1"})
    too_long = client.post("/api/v1/voice/transcribe", files={"audio": ("a.webm", b"x", "audio/webm")}, data={"duration_seconds": "31"})
    assert bad_type.status_code == 415
    assert empty.status_code == 400
    assert too_long.status_code == 422

    transcript = client.post("/api/v1/voice/transcribe", files={"audio": ("a.webm", b"audio", "audio/webm")}, data={"duration_seconds": "1", "language_code": "unknown"})
    assert transcript.status_code == 200
    emergency = client.post("/api/v1/chat", json={"message": transcript.json()["transcript"], "language": transcript.json()["language"]})
    assert emergency.status_code == 200
    assert emergency.json()["is_emergency"] is True

    audio = client.post("/api/v1/voice/synthesize", json={"text": "Emergency guidance", "language": "en"})
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/mpeg"
    assert audio.content == b"mock-mp3"


