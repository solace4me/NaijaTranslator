r"""Transcribe one audio file with NaijaVox (settings come from .env).

    python test_naijavox.py test.m4a
"""
import sys
import time

from pipeline import asr

if len(sys.argv) < 2:
    sys.exit("Usage: python test_naijavox.py <audio file>")

t0 = time.perf_counter()
asr.get_model()
print(f"Model loaded in {time.perf_counter() - t0:.1f}s  ({asr.MODEL_DIR}, {asr.COMPUTE_TYPE})")

r = asr.transcribe(sys.argv[1])
print(f"Audio length:  {r['audio_seconds']:.1f}s")
print(f"Transcribed in {r['seconds']:.1f}s  (language hint: {asr.LANGUAGE}, beam {asr.BEAM_SIZE})")
print("Transcript:")
print(r["text"])
