"""
Dev script: convert first 200 chars of a chapter to audio and save to output/test_sample.aac
Run with: python dev_sample_test.py
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from src.epub_parser import parse_epub, discover_epubs
from src.tts_client import create_client, text_to_speech

load_dotenv()

base_url = os.environ["TTS_API_BASE_URL"]
api_key = os.environ["TTS_API_KEY"]
model = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
voice = os.environ.get("TTS_VOICE", "cedar")
fmt = os.environ.get("TTS_FORMAT", "aac")

epubs = discover_epubs("./input")
if not epubs:
    print("No EPUBs found in ./input")
    exit(1)

epub_path = epubs[0]
print(f"Using: {epub_path.name}")

book = parse_epub(epub_path)
chapter = book.chapters[0]
sample_text = chapter.text[:200]

print(f"Chapter: {chapter.title}")
print(f"Sample text ({len(sample_text)} chars):\n{sample_text}\n")

client = create_client(base_url, api_key)
print(f"Calling TTS API (model={model}, voice={voice}, format={fmt})...")
audio = text_to_speech(client, sample_text, model=model, voice=voice, fmt=fmt)

out_path = Path("output") / f"test_sample.{fmt}"
out_path.parent.mkdir(exist_ok=True)
out_path.write_bytes(audio)

print(f"Saved {len(audio):,} bytes → {out_path}")
print("Listen to verify the voice and audio quality.")
