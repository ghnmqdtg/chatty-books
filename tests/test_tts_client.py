from unittest.mock import MagicMock, patch

from src.tts_client import _split_text, text_to_speech, VOICE_INSTRUCTION


# --- _split_text ---

def test_split_short_text_no_split():
    text = "Hello world."
    chunks = _split_text(text)
    assert chunks == ["Hello world."]


def test_split_long_text_on_newline():
    para = "A" * 2000
    text = "\n".join([para, para])  # 4001 chars total
    chunks = _split_text(text)
    assert len(chunks) == 2
    assert all(len(c) <= 3800 for c in chunks)


def test_split_preserves_all_content():
    paras = ["Para " + str(i) + " " + "x" * 500 for i in range(10)]
    text = "\n".join(paras)
    chunks = _split_text(text)
    rejoined = "\n".join(chunks)
    for para in paras:
        assert para in rejoined


def test_split_very_long_single_paragraph():
    text = "X" * 10000
    chunks = _split_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 3800 for c in chunks)


def test_split_empty_chunks_excluded():
    text = "\n\n\n".join(["Hello", "", "World"])
    chunks = _split_text(text)
    assert all(c.strip() for c in chunks)


# --- text_to_speech (mocked) ---

def _make_mock_client(audio_bytes: bytes = b"AUDIO") -> MagicMock:
    mock_response = MagicMock()
    mock_response.read.return_value = audio_bytes
    mock_client = MagicMock()
    mock_client.audio.speech.create.return_value = mock_response
    return mock_client


def test_tts_single_chunk_calls_api_once():
    client = _make_mock_client(b"CHUNK1")
    result = text_to_speech(client, "Short text.", model="gpt-4o-mini-tts", voice="cedar", fmt="aac")
    assert client.audio.speech.create.call_count == 1
    assert result == b"CHUNK1"


def test_tts_uses_voice_instruction():
    client = _make_mock_client()
    text_to_speech(client, "Hello.", model="gpt-4o-mini-tts", voice="cedar", fmt="aac")
    call_kwargs = client.audio.speech.create.call_args.kwargs
    assert call_kwargs["instructions"] == VOICE_INSTRUCTION


def test_tts_multi_chunk_concatenates():
    client = _make_mock_client(b"PART")
    long_text = "\n".join(["A" * 2000, "B" * 2000])  # forces 2 chunks
    result = text_to_speech(client, long_text, model="gpt-4o-mini-tts", voice="cedar", fmt="aac")
    assert client.audio.speech.create.call_count == 2
    assert result == b"PARTPART"


def test_tts_passes_correct_model_voice_format():
    client = _make_mock_client()
    text_to_speech(client, "Test.", model="gpt-4o-mini-tts", voice="cedar", fmt="mp3")
    kwargs = client.audio.speech.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o-mini-tts"
    assert kwargs["voice"] == "cedar"
    assert kwargs["response_format"] == "mp3"
