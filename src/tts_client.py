from __future__ import annotations

from openai import OpenAI

VOICE_INSTRUCTION = (
    "Speak as a calm, thoughtful book narrator — warm and conversational, "
    "like a knowledgeable friend sharing ideas with you. Maintain steady "
    "pacing with natural pauses at punctuation. Be clear and grounded, "
    "neither theatrical nor flat. When reading lists or quoted material, "
    "give them slight emphasis without exaggeration."
)

_MAX_CHUNK_CHARS = 3800


def create_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def text_to_speech(
    client: OpenAI,
    text: str,
    model: str = "gpt-4o-mini-tts",
    voice: str = "cedar",
    fmt: str = "aac",
    instructions: str = VOICE_INSTRUCTION,
) -> bytes:
    chunks = _split_text(text)
    audio_parts: list[bytes] = []
    for chunk in chunks:
        response = client.audio.speech.create(
            model=model,
            voice=voice,
            input=chunk,
            response_format=fmt,
            instructions=instructions,
        )
        audio_parts.append(response.read())
    return b"".join(audio_parts)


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
        # Single paragraph longer than limit: split mid-sentence
        if para_len > _MAX_CHUNK_CHARS:
            for i in range(0, len(para), _MAX_CHUNK_CHARS):
                chunks.append(para[i : i + _MAX_CHUNK_CHARS])
        else:
            current_parts.append(para)
            current_len += para_len

    if current_parts:
        chunks.append("\n".join(current_parts))

    return [c for c in chunks if c.strip()]
