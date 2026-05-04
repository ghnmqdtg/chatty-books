import io
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.tts_client import (
    _split_text,
    _split_at_sentences,
    _pcm_to_wav,
    _parse_retry_delay,
    _detect_lang,
    _generate_chunk_kokoro,
    text_to_speech,
    NARRATOR_PROMPT,
    _SPEED_TAG,
)


# --- _split_text ---

def test_split_short_text_no_split():
    chunks = _split_text("Hello world.")
    assert chunks == ["Hello world."]


def test_split_long_text_on_newline():
    para = "A" * 1600
    chunks = _split_text("\n".join([para, para]))
    assert len(chunks) == 2
    assert all(len(c) <= 3000 for c in chunks)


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
    assert all(len(c) <= 3000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk[-1] in "。！？…!?."


def test_split_empty_chunks_excluded():
    chunks = _split_text("\n\n\n".join(["Hello", "", "World"]))
    assert all(c.strip() for c in chunks)


# --- _split_at_sentences ---

def test_split_at_sentences_cuts_at_chinese_period():
    sentence = "第一句。" * 1000  # ~4000 chars
    chunks = _split_at_sentences(sentence)
    assert all(len(c) <= 3000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk.endswith("。")


def test_split_at_sentences_cuts_at_western_period():
    sentence = "This is a sentence. " * 200  # ~4000 chars
    chunks = _split_at_sentences(sentence)
    assert all(len(c) <= 3000 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk[-1] in ".!?"


def test_split_at_sentences_fallback_when_no_boundary():
    text = "A" * 9000
    chunks = _split_at_sentences(text)
    assert all(len(c) <= 3000 for c in chunks)
    assert "".join(chunks) == text


# --- _parse_retry_delay ---

def test_parse_retry_delay_extracts_seconds():
    msg = "retryDelay': '39s'"
    assert _parse_retry_delay(msg) == 41.0  # 39 + 2s buffer


def test_parse_retry_delay_fallback_when_missing():
    assert _parse_retry_delay("some other error") == 60.0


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
    long_text = "\n".join(["A" * 2000, "B" * 2000])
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


# --- chunk_cache_dir ---

def test_chunk_cache_saves_pcm_to_disk(tmp_path):
    pcm = b"\x01\x02" * 100
    client = _make_mock_client(pcm)
    text_to_speech(client, "Short text.", chunk_cache_dir=tmp_path)
    cache_file = tmp_path / "0001.pcm"
    assert cache_file.exists()
    assert cache_file.read_bytes() == pcm


def test_chunk_cache_hit_skips_api_call(tmp_path):
    cached_pcm = b"\xAB\xCD" * 100
    (tmp_path / "0001.pcm").write_bytes(cached_pcm)
    client = _make_mock_client()
    text_to_speech(client, "Short text.", chunk_cache_dir=tmp_path)
    assert client.models.generate_content.call_count == 0


def test_chunk_cache_partial_resume(tmp_path):
    pcm_chunk = b"\x01\x00" * 100
    cached_pcm = b"\xFF\x00" * 100
    # Pre-cache only chunk 1; chunk 2 must be generated
    (tmp_path / "0001.pcm").write_bytes(cached_pcm)
    client = _make_mock_client(pcm_chunk)
    long_text = "\n".join(["A" * 2000, "B" * 2000])
    result = text_to_speech(client, long_text, chunk_cache_dir=tmp_path)
    assert client.models.generate_content.call_count == 1
    with wave.open(io.BytesIO(result), "rb") as wf:
        assert wf.getnframes() == 200


def test_chunk_cache_creates_dir_if_missing(tmp_path):
    cache_dir = tmp_path / "subdir" / "cache"
    client = _make_mock_client()
    text_to_speech(client, "Short text.", chunk_cache_dir=cache_dir)
    assert (cache_dir / "0001.pcm").exists()


# --- Kokoro backend ---

def _make_mock_pipeline(audio: np.ndarray | None = None) -> MagicMock:
    if audio is None:
        audio = np.zeros(100, dtype=np.float32)
    pipeline = MagicMock()
    pipeline.return_value = iter([("", "", audio)])
    return pipeline


def _make_mock_pipelines(audio: np.ndarray | None = None) -> dict:
    pipeline = _make_mock_pipeline(audio)
    return {"z": pipeline, "a": pipeline}


# --- _detect_lang ---

def test_detect_lang_chinese():
    assert _detect_lang("這是一段中文文字，用來測試語言偵測功能。") == "z"


def test_detect_lang_english():
    assert _detect_lang("This is a sentence in English without any Chinese characters.") == "a"


def test_detect_lang_mixed_mostly_chinese():
    # >15% CJK → Chinese
    assert _detect_lang("中文" * 10 + "abc") == "z"


def test_detect_lang_mixed_mostly_english():
    # <15% CJK → English
    assert _detect_lang("abc" * 50 + "中") == "a"


# --- _generate_chunk_kokoro ---

def test_generate_chunk_kokoro_returns_pcm_bytes():
    audio = np.array([0.5, -0.5, 0.0], dtype=np.float32)
    pipeline = _make_mock_pipeline(audio)
    pcm = _generate_chunk_kokoro(pipeline, "Test.", "zf_001", 1.0)
    assert isinstance(pcm, bytes)
    assert len(pcm) == 6  # 3 float32 samples × 2 bytes (int16)


def test_generate_chunk_kokoro_clips_values():
    audio = np.array([2.0, -2.0], dtype=np.float32)  # beyond ±1.0
    pipeline = _make_mock_pipeline(audio)
    pcm = _generate_chunk_kokoro(pipeline, "Test.", "zf_001", 1.0)
    samples = np.frombuffer(pcm, dtype=np.int16)
    assert samples[0] == 32767
    assert samples[1] == -32768


def test_generate_chunk_kokoro_empty_response():
    pipeline = MagicMock()
    pipeline.return_value = iter([])  # no audio yielded
    pcm = _generate_chunk_kokoro(pipeline, "Test.", "zf_001", 1.0)
    assert pcm == b""


# --- text_to_speech with Kokoro engine ---

def test_tts_kokoro_returns_valid_wav():
    pipelines = _make_mock_pipelines()
    result = text_to_speech(pipelines, "這是測試文字。")
    with wave.open(io.BytesIO(result), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000


def test_tts_kokoro_selects_zh_pipeline_for_chinese():
    zh_pipeline = _make_mock_pipeline()
    en_pipeline = _make_mock_pipeline()
    pipelines = {"z": zh_pipeline, "a": en_pipeline}
    text_to_speech(pipelines, "這是中文。")
    assert zh_pipeline.call_count == 1
    assert en_pipeline.call_count == 0


def test_tts_kokoro_selects_en_pipeline_for_english():
    zh_pipeline = _make_mock_pipeline()
    en_pipeline = _make_mock_pipeline()
    pipelines = {"z": zh_pipeline, "a": en_pipeline}
    text_to_speech(pipelines, "This is English text.")
    assert en_pipeline.call_count == 1
    assert zh_pipeline.call_count == 0


def test_tts_kokoro_chunk_cache(tmp_path):
    pipelines = _make_mock_pipelines()
    text_to_speech(pipelines, "短句。", chunk_cache_dir=tmp_path)
    assert (tmp_path / "0001.pcm").exists()
    # Second call should hit cache, not call pipeline
    pipelines2 = _make_mock_pipelines()
    text_to_speech(pipelines2, "短句。", chunk_cache_dir=tmp_path)
    assert pipelines2["z"].call_count == 0
