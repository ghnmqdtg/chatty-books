import io
import wave
from unittest.mock import MagicMock

from src.tts_client import (
    _split_text,
    _split_at_sentences,
    _pcm_to_wav,
    text_to_speech,
    NARRATOR_PROMPT,
    _SPEED_TAG,
)


# --- _split_text ---

def test_split_short_text_no_split():
    chunks = _split_text("Hello world.")
    assert chunks == ["Hello world."]


def test_split_long_text_on_newline():
    para = "A" * 3000
    chunks = _split_text("\n".join([para, para]))
    assert len(chunks) == 2
    assert all(len(c) <= 6000 for c in chunks)


def test_split_preserves_all_content():
    paras = ["Para " + str(i) + " " + "x" * 500 for i in range(10)]
    chunks = _split_text("\n".join(paras))
    rejoined = "\n".join(chunks)
    for para in paras:
        assert para in rejoined


def test_split_very_long_single_paragraph_uses_sentence_split():
    sentence = "這是一個句子。" * 1500  # ~10500 chars
    chunks = _split_text(sentence)
    assert len(chunks) > 1
    assert all(len(c) <= 6000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk[-1] in "。！？…!?."


def test_split_empty_chunks_excluded():
    chunks = _split_text("\n\n\n".join(["Hello", "", "World"]))
    assert all(c.strip() for c in chunks)


# --- _split_at_sentences ---

def test_split_at_sentences_cuts_at_chinese_period():
    sentence = "第一句。" * 2000  # ~8000 chars
    chunks = _split_at_sentences(sentence)
    assert all(len(c) <= 6000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk.endswith("。")


def test_split_at_sentences_cuts_at_western_period():
    sentence = "This is a sentence. " * 400  # ~8000 chars
    chunks = _split_at_sentences(sentence)
    assert all(len(c) <= 6000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk[-1] in ".!?"


def test_split_at_sentences_fallback_when_no_boundary():
    text = "A" * 15000
    chunks = _split_at_sentences(text)
    assert all(len(c) <= 6000 for c in chunks)
    assert "".join(chunks) == text


def test_split_at_sentences_short_text_unchanged():
    text = "短句。"
    assert _split_at_sentences(text) == [text]


# --- _pcm_to_wav ---

def test_pcm_to_wav_produces_valid_wav():
    pcm = b"\x00\x00" * 24000  # 1 second of silence at 24kHz 16-bit
    wav_bytes = _pcm_to_wav(pcm)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 24000


# --- text_to_speech (mocked Gemini client) ---

def _make_mock_client(pcm_bytes: bytes = b"\x00\x00" * 100) -> MagicMock:
    part = MagicMock()
    part.inline_data.data = pcm_bytes
    candidate = MagicMock()
    candidate.content.parts = [part]
    response = MagicMock()
    response.candidates = [candidate]
    client = MagicMock()
    client.models.generate_content.return_value = response
    return client


def test_tts_single_chunk_calls_api_once():
    client = _make_mock_client()
    result = text_to_speech(client, "Short text.")
    assert client.models.generate_content.call_count == 1
    with wave.open(io.BytesIO(result), "rb") as wf:
        assert wf.getnchannels() == 1


def test_tts_content_includes_narrator_prompt_and_speed_tag():
    client = _make_mock_client()
    text_to_speech(client, "測試文字。")
    content = client.models.generate_content.call_args.kwargs["contents"]
    assert content.startswith(NARRATOR_PROMPT)
    assert _SPEED_TAG in content
    assert "測試文字。" in content


def test_tts_narrator_prompt_before_speed_tag_before_text():
    client = _make_mock_client()
    text_to_speech(client, "書本內容。")
    content = client.models.generate_content.call_args.kwargs["contents"]
    prompt_end = content.index(NARRATOR_PROMPT) + len(NARRATOR_PROMPT)
    speed_pos = content.index(_SPEED_TAG)
    text_pos = content.index("書本內容。")
    assert prompt_end <= speed_pos < text_pos


def test_tts_multi_chunk_concatenates_pcm():
    pcm_chunk = b"\x01\x00" * 100
    client = _make_mock_client(pcm_chunk)
    long_text = "\n".join(["A" * 4000, "B" * 4000])
    result = text_to_speech(client, long_text)
    assert client.models.generate_content.call_count == 2
    with wave.open(io.BytesIO(result), "rb") as wf:
        assert wf.getnframes() == 200


def test_tts_passes_correct_model_and_voice():
    client = _make_mock_client()
    text_to_speech(client, "Test.", model="gemini-2.5-pro-preview-tts", voice="Kore")
    call_kwargs = client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-pro-preview-tts"
    speech_cfg = call_kwargs["config"].speech_config
    assert speech_cfg.voice_config.prebuilt_voice_config.voice_name == "Kore"
