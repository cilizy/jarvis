import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_sends_balanced_latency_and_assembles_stream():
    import tts
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3" + b"\x00" * 100)

    async with _client(handler) as c:
        r = await tts.synthesize_chunk("Good evening, sir.", api_key="k", voice_id="v", client=c)
    assert seen["url"] == tts.FISH_TTS_URL
    assert seen["auth"] == "Bearer k"
    assert seen["body"] == {"text": "Good evening, sir.", "reference_id": "v",
                            "format": "mp3", "mp3_bitrate": 128, "latency": "balanced"}
    assert r is not None and r.audio.startswith(b"ID3") and len(r.audio) == 103
    assert r.first_byte_sec >= 0 and r.total_sec >= r.first_byte_sec


@pytest.mark.asyncio
async def test_non_200_returns_none():
    import tts
    async with _client(lambda req: httpx.Response(401, content=b"nope")) as c:
        assert await tts.synthesize_chunk("x", api_key="k", voice_id="v", client=c) is None


@pytest.mark.asyncio
async def test_transport_error_returns_none():
    import tts

    def boom(request):
        raise httpx.ConnectError("down")

    async with _client(boom) as c:
        assert await tts.synthesize_chunk("x", api_key="k", voice_id="v", client=c) is None


@pytest.mark.asyncio
async def test_empty_text_or_missing_key_short_circuits():
    import tts
    calls = []

    async with _client(lambda req: calls.append(1) or httpx.Response(200, content=b"x")) as c:
        assert await tts.synthesize_chunk("   ", api_key="k", voice_id="v", client=c) is None
        assert await tts.synthesize_chunk("hi", api_key="", voice_id="v", client=c) is None
    assert calls == []


# ---------------------------------------------------------------------------
# ElevenLabs
# ---------------------------------------------------------------------------

def test_provider_prefers_elevenlabs_when_its_key_is_set():
    import tts
    cfg = tts.provider_from_env({"ELEVENLABS_API_KEY": "e", "FISH_API_KEY": "f"})
    assert cfg.provider == tts.PROVIDER_ELEVENLABS
    assert cfg.api_key == "e"
    assert cfg.voice_id == tts.ELEVENLABS_DEFAULT_VOICE
    assert cfg.model_id == tts.ELEVENLABS_DEFAULT_MODEL


def test_provider_falls_back_to_fish_and_honours_override():
    import tts
    assert tts.provider_from_env({"FISH_API_KEY": "f"}).provider == tts.PROVIDER_FISH
    cfg = tts.provider_from_env({"ELEVENLABS_API_KEY": "e", "FISH_API_KEY": "f",
                                 "TTS_PROVIDER": "fish", "FISH_VOICE_ID": "vid"})
    assert cfg.provider == tts.PROVIDER_FISH and cfg.api_key == "f" and cfg.voice_id == "vid"


def test_provider_with_no_keys_is_unconfigured():
    import tts
    assert not tts.provider_from_env({}).configured


@pytest.mark.asyncio
async def test_elevenlabs_request_shape():
    import tts
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url
        seen["key"] = request.headers.get("xi-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3" + b"\x00" * 10)

    cfg = tts.provider_from_env({"ELEVENLABS_API_KEY": "e", "ELEVENLABS_VOICE_ID": "voice1",
                                 "ELEVENLABS_LANGUAGE": "EN"})
    async with _client(handler) as c:
        r = await tts.synthesize("Very good, sir.", cfg, client=c)
    assert r is not None and r.audio.startswith(b"ID3")
    assert seen["url"].path == "/v1/text-to-speech/voice1/stream"
    assert seen["url"].params["output_format"] == "mp3_44100_128"
    assert seen["key"] == "e"
    assert seen["body"]["text"] == "Very good, sir."
    assert seen["body"]["model_id"] == tts.ELEVENLABS_DEFAULT_MODEL
    assert seen["body"]["language_code"] == "en"
    assert "voice_settings" in seen["body"]


@pytest.mark.asyncio
async def test_elevenlabs_without_language_lets_the_model_detect_it():
    import tts
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3")

    cfg = tts.provider_from_env({"ELEVENLABS_API_KEY": "e"})
    async with _client(handler) as c:
        await tts.synthesize("Hallo.", cfg, client=c)
    assert "language_code" not in seen["body"]


@pytest.mark.asyncio
async def test_elevenlabs_error_returns_none():
    import tts
    cfg = tts.provider_from_env({"ELEVENLABS_API_KEY": "e"})
    async with _client(lambda req: httpx.Response(401, content=b"bad key")) as c:
        assert await tts.synthesize("x", cfg, client=c) is None
