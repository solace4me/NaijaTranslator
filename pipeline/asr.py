"""Speech recognition stage: NaijaVox-2.0 (CTranslate2 / faster-whisper).

The model is loaded once and shared by all requests. A lock makes sure only
one transcription uses the GPU at a time.
"""
import io
import os
import threading
import time

# On Windows, pip-installed NVIDIA libraries put their DLLs inside
# site-packages\nvidia\...\bin, which Windows does not search by default.
# (On Linux, LD_LIBRARY_PATH is set in the venv's activate script instead.)
if os.name == "nt":
    import glob
    import site

    for _sp in site.getsitepackages():
        for _dll_dir in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
            os.add_dll_directory(_dll_dir)
            os.environ["PATH"] = _dll_dir + os.pathsep + os.environ["PATH"]

import av
import numpy as np
from dotenv import load_dotenv
from faster_whisper import WhisperModel

load_dotenv()

MODEL_DIR = os.getenv("NAIJAVOX_MODEL_DIR", "naijavox-ct2")
DEVICE = os.getenv("NAIJAVOX_DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("NAIJAVOX_COMPUTE_TYPE", "int8_float16")
# "yo" works best for mixed Yoruba/English/Pidgin speech in our tests;
# automatic language detection crashes on the converted model.
LANGUAGE = os.getenv("NAIJAVOX_LANGUAGE", "yo")
BEAM_SIZE = int(os.getenv("NAIJAVOX_BEAM_SIZE", "1"))
SAMPLE_RATE = 16000

_model = None
_load_lock = threading.Lock()
_gpu_lock = threading.Lock()


def get_model():
    """Load the model on first use (or at server start)."""
    global _model
    with _load_lock:
        if _model is None:
            _model = WhisperModel(MODEL_DIR, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _model


def load_audio(source, sr=SAMPLE_RATE):
    """Decode a file path or raw bytes (wav, m4a, webm, ...) to 16 kHz mono float32.

    Decoding is done here rather than inside faster-whisper, because
    faster-whisper's own decoder passes an option (metadata_errors) that
    newer PyAV versions removed.
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
    chunks = []
    with av.open(source) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(source):
    """Return dict with text, seconds (transcription time) and audio_seconds."""
    audio = load_audio(source)
    duration = len(audio) / SAMPLE_RATE
    if duration < 0.2:
        return {"text": "", "seconds": 0.0, "audio_seconds": duration}
    model = get_model()
    with _gpu_lock:
        t0 = time.perf_counter()
        segments, _info = model.transcribe(
            audio,
            language=LANGUAGE,
            beam_size=BEAM_SIZE,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        seconds = time.perf_counter() - t0
    return {"text": text, "seconds": seconds, "audio_seconds": duration}
