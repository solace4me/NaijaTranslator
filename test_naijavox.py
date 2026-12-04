r"""Quick test of the converted NaijaVox model.

Usage (in PowerShell, from this folder, with .venv activated):
    python test_naijavox.py test.m4a
    python test_naijavox.py test.m4a en
Second argument is the language hint: yo (default), en, or none.
"""
import os
import sys
import time

# On Windows, the pip-installed NVIDIA libraries (cuBLAS, cuDNN) put their
# DLLs inside site-packages\nvidia\...\bin, which Windows does not search.
# Add those folders so CTranslate2 can find cublas64_12.dll etc.
if os.name == "nt":
    import glob
    import site
    for sp in site.getsitepackages():
        for dll_dir in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.add_dll_directory(dll_dir)
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ["PATH"]

import av
import numpy as np
from faster_whisper import WhisperModel


def load_audio(path, sr=16000):
    """Decode any audio file to 16 kHz mono float32.

    Done here instead of in faster-whisper, because faster-whisper's own
    decoder passes an option (metadata_errors) that newer PyAV removed.
    """
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    with av.open(path) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) / 32768.0


if len(sys.argv) < 2:
    sys.exit("Usage: python test_naijavox.py <audio file> [yo|en|none]")

audio_path = sys.argv[1]
lang = sys.argv[2] if len(sys.argv) > 2 else "yo"
lang = None if lang == "none" else lang

t0 = time.perf_counter()
model = WhisperModel("naijavox-ct2", device="cuda", compute_type="int8_float16")
print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

audio = load_audio(audio_path)

t1 = time.perf_counter()
segments, info = model.transcribe(audio, language=lang, beam_size=1)
text = " ".join(s.text.strip() for s in segments)  # transcription runs here
elapsed = time.perf_counter() - t1

print(f"Audio length:  {len(audio) / 16000:.1f}s")
print(f"Transcribed in {elapsed:.1f}s  (language hint: {lang or 'auto'})")
print("Transcript:")
print(text)
