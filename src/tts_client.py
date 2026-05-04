from __future__ import annotations

import io
import re
import time
import wave
from pathlib import Path

from google import genai
from google.genai import types

# Narrator persona prepended to every TTS chunk.
# The [very fast] tag controls pacing via Gemini's inline style syntax.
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

# Speed tag placed immediately before the book text.
# Gemini TTS interprets bracket-style tags as inline pacing directives.
_SPEED_TAG = "[very fast] "

_MAX_CHUNK_CHARS = 3000

# Gemini TTS output: PCM 24kHz mono 16-bit
_GEMINI_SAMPLE_RATE = 24000
_GEMINI_CHANNELS = 1
_GEMINI_SAMPLE_WIDTH = 2  # bytes (16-bit)

# Sentence-ending punctuation (Chinese + Western)
_SENTENCE_END = frozenset("。！？…!?.")


def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


_MAX_RETRIES = 5
_RETRY_DELAY_DEFAULT = 60.0  # fallback wait when API doesn't specify


def _parse_retry_delay(error_msg: str) -> float:
    match = re.search(r"retryDelay.*?(\d+)s", error_msg)
    return float(match.group(1)) + 2 if match else _RETRY_DELAY_DEFAULT


def text_to_speech(
    client: genai.Client,
    text: str,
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
    pcm_parts: list[bytes] = []
    for i, chunk in enumerate(chunks, start=1):
        if on_chunk:
            on_chunk(i, len(chunks))
        if chunk_cache_dir is not None:
            cache_path = Path(chunk_cache_dir) / f"{i:04d}.pcm"
            if cache_path.exists():
                pcm_parts.append(cache_path.read_bytes())
                continue
            pcm = _generate_chunk(client, chunk, model, voice)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(pcm)
            pcm_parts.append(pcm)
        else:
            pcm_parts.append(_generate_chunk(client, chunk, model, voice))
    return _pcm_to_wav(b"".join(pcm_parts))


def _generate_chunk(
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
            # Model returned a response but no audio — treat as transient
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
                delay = 2 ** attempt  # 2s, 4s, 8s …
            else:
                raise  # unexpected error — don't retry
            time.sleep(delay)
    raise RuntimeError(
        f"Gemini TTS failed after {_MAX_RETRIES} attempts: {last_exc}"
    )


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
        para_len = len(para) + 1  # +1 for the newline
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
