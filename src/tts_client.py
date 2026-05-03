from __future__ import annotations

import io
import wave

from google import genai
from google.genai import types

# Used only when the provider supports it (e.g. gpt-4o-mini-tts).
# Gemini TTS has no instructions parameter — voice style comes from voice selection.
VOICE_INSTRUCTION = (
    "Speak as a calm, thoughtful book narrator — warm and conversational, "
    "like a knowledgeable friend sharing ideas with you. Maintain steady "
    "pacing with natural pauses at punctuation. Be clear and grounded, "
    "neither theatrical nor flat. When reading lists or quoted material, "
    "give them slight emphasis without exaggeration."
)

_MAX_CHUNK_CHARS = 6000
_PLAYBACK_SPEED = 1.25

# Gemini TTS output: PCM 24kHz mono 16-bit
_GEMINI_SAMPLE_RATE = 24000
_GEMINI_CHANNELS = 1
_GEMINI_SAMPLE_WIDTH = 2  # bytes (16-bit)


def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def text_to_speech(
    client: genai.Client,
    text: str,
    model: str = "gemini-2.5-flash-preview-tts",
    voice: str = "Sadaltager",
    fmt: str = "wav",
) -> bytes:
    chunks = _split_text(text)
    pcm_parts: list[bytes] = []
    for chunk in chunks:
        response = client.models.generate_content(
            model=model,
            contents=chunk,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice,
                        )
                    )
                ),
            ),
        )
        pcm_parts.append(response.candidates[0].content.parts[0].inline_data.data)
    return _pcm_to_wav(b"".join(pcm_parts))


def _pcm_to_wav(pcm_data: bytes, speed: float = _PLAYBACK_SPEED) -> bytes:
    # Writing a higher sample rate into the header makes players decode the
    # same PCM frames faster, achieving speed-up without resampling.
    effective_rate = int(_GEMINI_SAMPLE_RATE * speed)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_GEMINI_CHANNELS)
        wf.setsampwidth(_GEMINI_SAMPLE_WIDTH)
        wf.setframerate(effective_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


# Sentence-ending punctuation (Chinese + Western)
_SENTENCE_END = frozenset("。！？…!?.")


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
        # Walk back from the limit to find the last sentence boundary
        cut = end
        while cut > start and text[cut - 1] not in _SENTENCE_END:
            cut -= 1
        if cut == start:
            # No sentence boundary found — fall back to the limit
            cut = end
        chunks.append(text[start:cut])
        start = cut
    return chunks
