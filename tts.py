"""
tts.py — speech synthesis, one request per sentence chunk.

Two providers, chosen by `provider_from_env()`:

- **ElevenLabs** (default when `ELEVENLABS_API_KEY` is set). Multilingual, so
  JARVIS can answer in German with a British butler's manner. The language is
  detected per chunk unless `ELEVENLABS_LANGUAGE` pins it, which matters
  because a handful of the server's fixed status lines are still English.
- **Fish Audio** (the original), used when only `FISH_API_KEY` is set.

The response is streamed so time-to-first-byte can be measured; the chunk is
returned whole because the browser decodes one complete MP3 per chunk.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx

log = logging.getLogger("jarvis.tts")

FISH_TTS_URL = "https://api.fish.audio/v1/tts"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"

# Calm, measured, a touch of dry character: a butler, not a radio host.
ELEVENLABS_DEFAULT_MODEL = "eleven_flash_v2_5"     # lowest latency, multilingual
ELEVENLABS_DEFAULT_VOICE = "wiF43F1vngB3iRFsbWhJ"  # "Nathaniel", RP English, dry wit
ELEVENLABS_VOICE_SETTINGS = {
    "stability": 0.55,
    "similarity_boost": 0.8,
    "style": 0.15,
    "use_speaker_boost": True,
    "speed": 1.0,
}

PROVIDER_ELEVENLABS = "elevenlabs"
PROVIDER_FISH = "fish"


@dataclass
class SynthResult:
    audio: bytes
    first_byte_sec: float
    total_sec: float


@dataclass(frozen=True)
class TTSConfig:
    provider: str
    api_key: str
    voice_id: str
    model_id: str = ELEVENLABS_DEFAULT_MODEL
    language: str = ""            # ISO 639-1, empty = detect per chunk

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def provider_from_env(env: Optional[dict] = None) -> TTSConfig:
    """Which voice to use, from the environment.

    `TTS_PROVIDER` wins when set; otherwise ElevenLabs if its key is present,
    else Fish Audio.
    """
    env = os.environ if env is None else env
    eleven_key = (env.get("ELEVENLABS_API_KEY") or "").strip()
    fish_key = (env.get("FISH_API_KEY") or "").strip()
    wanted = (env.get("TTS_PROVIDER") or "").strip().lower()
    if wanted not in (PROVIDER_ELEVENLABS, PROVIDER_FISH):
        wanted = PROVIDER_ELEVENLABS if eleven_key or not fish_key else PROVIDER_FISH
    if wanted == PROVIDER_ELEVENLABS:
        return TTSConfig(
            provider=PROVIDER_ELEVENLABS,
            api_key=eleven_key,
            voice_id=(env.get("ELEVENLABS_VOICE_ID") or "").strip() or ELEVENLABS_DEFAULT_VOICE,
            model_id=(env.get("ELEVENLABS_MODEL") or "").strip() or ELEVENLABS_DEFAULT_MODEL,
            language=(env.get("ELEVENLABS_LANGUAGE") or "").strip().lower(),
        )
    return TTSConfig(
        provider=PROVIDER_FISH,
        api_key=fish_key,
        voice_id=(env.get("FISH_VOICE_ID") or "").strip() or "612b878b113047d9a770c069c8b4fdfe",
    )


def _request_for(text: str, cfg: TTSConfig, latency: str) -> tuple[str, dict, dict, Optional[dict]]:
    """(url, headers, json body, query params) for one chunk."""
    if cfg.provider == PROVIDER_ELEVENLABS:
        body = {"text": text, "model_id": cfg.model_id,
                "voice_settings": dict(ELEVENLABS_VOICE_SETTINGS)}
        if cfg.language:
            body["language_code"] = cfg.language
        return (ELEVENLABS_TTS_URL.format(voice_id=cfg.voice_id),
                {"xi-api-key": cfg.api_key, "Content-Type": "application/json",
                 "Accept": "audio/mpeg"},
                body,
                {"output_format": "mp3_44100_128"})
    return (FISH_TTS_URL,
            {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"},
            {"text": text, "reference_id": cfg.voice_id, "format": "mp3",
             "mp3_bitrate": 128, "latency": latency},
            None)


async def synthesize(text: str, cfg: TTSConfig, *,
                     client: Optional[httpx.AsyncClient] = None,
                     latency: str = "balanced", timeout: float = 15.0) -> Optional[SynthResult]:
    """One chunk of speech from whichever provider `cfg` names, or None."""
    text = (text or "").strip()
    if not text or not cfg.api_key:
        return None
    url, headers, body, params = _request_for(text, cfg, latency)
    own = client is None
    client = client or httpx.AsyncClient(timeout=timeout)
    t0 = time.monotonic()
    first: Optional[float] = None
    buf = bytearray()
    try:
        async with client.stream("POST", url, headers=headers, json=body,
                                 params=params, timeout=timeout) as resp:
            if resp.status_code != 200:
                log.error(f"TTS ({cfg.provider}) {resp.status_code} for {text[:40]!r}")
                return None
            async for part in resp.aiter_bytes():
                if first is None:
                    first = time.monotonic() - t0
                buf.extend(part)
    except (httpx.HTTPError, OSError) as e:
        log.error(f"TTS ({cfg.provider}) error: {e}")
        return None
    finally:
        if own:
            try:
                await client.aclose()
            except Exception as e:      # never turn a clean None into an exception
                log.debug(f"TTS client close failed: {e}")
    if not buf:
        return None
    return SynthResult(bytes(buf), first if first is not None else 0.0, time.monotonic() - t0)


async def synthesize_chunk(text: str, *, api_key: str, voice_id: str,
                           client: Optional[httpx.AsyncClient] = None,
                           latency: str = "balanced", timeout: float = 15.0) -> Optional[SynthResult]:
    """Fish Audio synthesis — kept for callers that name Fish explicitly."""
    cfg = TTSConfig(provider=PROVIDER_FISH, api_key=api_key, voice_id=voice_id)
    return await synthesize(text, cfg, client=client, latency=latency, timeout=timeout)
