"""Text-to-speech stage: OpenAI TTS.

Uses its own key setting so the LLM can come from a different provider.
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

TTS_MODEL = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")
client = OpenAI(
    api_key=os.getenv("TTS_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
)


def synthesize(text):
    """Return (mp3 bytes, seconds taken)."""
    t0 = time.perf_counter()
    resp = client.audio.speech.create(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        input=text,
        response_format="mp3",
    )
    return resp.content, time.perf_counter() - t0
