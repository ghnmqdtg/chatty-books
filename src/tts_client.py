from __future__ import annotations

import io
import re
import time
import wave
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Gemini backend constants
# ---------------------------------------------------------------------------

NARRATOR_PROMPT = """\
專業的臺灣旁白，職業是有聲書配音員，語調沉穩，專業，擅長將困難的文字轉化為簡單的概念，讓人容易吸收。

Audio Profile
The persona is a seasoned Taiwanese audiobook narrator and professional educator. \
This character possesses a voice that is calm, steady, and authoritative yet deeply \
approachable. They have a talent for deconstructing intricate jargon into digestible \
insights, acting as a bridge between complex knowledge and the everyday listener.

Scene
The setting is a high-end, silent recording booth filled with the warm glow of a desk \
lamp. The environment is intimate and focused, designed for long-form storytelling where \
every nuance of the voice is captured.

Director's Notes
Pacing: Speak as fast as possible
Deliver the text in a clear 台灣口音. The tone should be consistently \
professional and composed. Avoid excessive emotional spikes; instead, use subtle \
intonation to highlight logical connections in the text. Pacing should be rhythmic and \
deliberate, with intentional pauses after significant points to facilitate understanding. \
Ensure the articulation is crisp but natural.

The narrator is introducing a difficult chapter in a non-fiction book, reassuring the \
listener that the upcoming information will be explained clearly and simply.

"""

_SPEED_TAG = "[very fast] "

_MAX_RETRIES = 5
_RETRY_DELAY_DEFAULT = 60.0

# ---------------------------------------------------------------------------
# Shared audio constants (both backends output 24kHz mono 16-bit)
# ---------------------------------------------------------------------------

_MAX_CHUNK_CHARS = 3000
_GEMINI_SAMPLE_RATE = 24000
_GEMINI_CHANNELS = 1
_GEMINI_SAMPLE_WIDTH = 2
_SENTENCE_END = frozenset("。！？…!?.")

# ---------------------------------------------------------------------------
# Kokoro backend
# ---------------------------------------------------------------------------

_ZH_REPO = "hexgrad/Kokoro-82M-v1.1-zh"
_EN_REPO = "hexgrad/Kokoro-82M"


def create_pipelines() -> dict:
    from kokoro import KModel, KPipeline  # lazy import — only when backend=kokoro
    zh_model = KModel(repo_id=_ZH_REPO).to("cpu").eval()
    en_model = KModel(repo_id=_EN_REPO).to("cpu").eval()
    return {
        "z": KPipeline(lang_code="z", repo_id=_ZH_REPO, model=zh_model),
        "a": KPipeline(lang_code="a", repo_id=_EN_REPO, model=en_model),
    }


def _detect_lang(text: str) -> str:
    cjk = sum(
        1 for c in text
        if "一" <= c <= "鿿"
        or "㐀" <= c <= "䶿"
        or "豈" <= c <= "﫿"
    )
    return "z" if cjk / max(len(text), 1) > 0.15 else "a"


def _generate_chunk_kokoro(pipeline, chunk: str, voice: str, speed: float) -> bytes:
    arrays = [audio for _, _, audio in pipeline(chunk, voice=voice, speed=speed)]
    if not arrays:
        return b""
    combined = np.concatenate(arrays)
    return (combined * 32767).clip(-32768, 32767).astype(np.int16).tobytes()


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _parse_retry_delay(error_msg: str) -> float:
    match = re.search(r"retryDelay.*?(\d+)s", error_msg)
    return float(match.group(1)) + 2 if match else _RETRY_DELAY_DEFAULT


def _generate_chunk_gemini(
    client: genai.Client,
    chunk: str,
    model: str,
    voice: str,
) -> bytes:
    content = NARRATOR_PROMPT + _SPEED_TAG + chunk
    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model, contents=content, config=config
            )
            data = response.candidates[0].content.parts[0].inline_data.data
            if data:
                return data
            raise RuntimeError(
                f"no audio in response (finish_reason="
                f"{getattr(response.candidates[0], 'finish_reason', 'unknown')})"
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if attempt == _MAX_RETRIES:
                break
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                delay = _parse_retry_delay(msg)
            elif "500" in msg or "INTERNAL" in msg:
                delay = 2 ** attempt
            else:
                raise
            time.sleep(delay)
    raise RuntimeError(
        f"Gemini TTS failed after {_MAX_RETRIES} attempts: {last_exc}"
    )


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def text_to_speech(
    engine,
    text: str,
    zh_voice: str = "zf_001",
    en_voice: str = "af_heart",
    speed: float = 1.0,
    model: str = "gemini-2.5-flash-preview-tts",
    voice: str = "Sadaltager",
    fmt: str = "wav",
    on_chunk: callable = None,
    max_chunks: int | None = None,
    chunk_cache_dir: Path | None = None,
) -> bytes:
    chunks = _split_text(text)
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    is_kokoro = isinstance(engine, dict)
    pcm_parts: list[bytes] = []

    for i, chunk in enumerate(chunks, start=1):
        if on_chunk:
            on_chunk(i, len(chunks))

        cache_path = Path(chunk_cache_dir) / f"{i:04d}.pcm" if chunk_cache_dir else None
        if cache_path is not None and cache_path.exists():
            pcm_parts.append(cache_path.read_bytes())
            continue

        if is_kokoro:
            lang = _detect_lang(chunk)
            v = zh_voice if lang == "z" else en_voice
            pcm = _generate_chunk_kokoro(engine[lang], chunk, v, speed)
        else:
            pcm = _generate_chunk_gemini(engine, chunk, model, voice)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(pcm)
        pcm_parts.append(pcm)

    return _pcm_to_wav(b"".join(pcm_parts))


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _pcm_to_wav(pcm_data: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_GEMINI_CHANNELS)
        wf.setsampwidth(_GEMINI_SAMPLE_WIDTH)
        wf.setframerate(_GEMINI_SAMPLE_RATE)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def _split_text(text: str) -> list[str]:
    if len(text) <= _MAX_CHUNK_CHARS:
        return [text]

    paragraphs = text.split("\n")
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para) + 1
        if current_len + para_len > _MAX_CHUNK_CHARS and current_parts:
            chunks.append("\n".join(current_parts))
            current_parts = []
            current_len = 0
        if para_len > _MAX_CHUNK_CHARS:
            chunks.extend(_split_at_sentences(para))
        else:
            current_parts.append(para)
            current_len += para_len

    if current_parts:
        chunks.append("\n".join(current_parts))

    return [c for c in chunks if c.strip()]


def _split_at_sentences(text: str) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + _MAX_CHUNK_CHARS
        if end >= len(text):
            chunks.append(text[start:])
            break
        cut = end
        while cut > start and text[cut - 1] not in _SENTENCE_END:
            cut -= 1
        if cut == start:
            cut = end
        chunks.append(text[start:cut])
        start = cut
    return chunks
