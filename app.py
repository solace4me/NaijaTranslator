r"""NaijaTranslator web app.

Mixed Yoruba / English / Nigerian Pidgin speech -> English text + speech.

Run (WSL, venv active):
    python app.py
then open http://localhost:5000
"""
import base64
import json
import logging
import os
import time
from functools import wraps

from dotenv import load_dotenv
from flask import (Flask, jsonify, redirect, render_template, request, session,
                   url_for)

from pipeline import asr, db, translate, tts

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY")
if not app.secret_key:
    raise SystemExit("FLASK_SECRET_KEY is missing from .env")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "0") == "1",
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,  # 10 MB per audio segment
)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("naijatranslator")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify(error="Not signed in"), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if db.verify_user(username, password):
            session.clear()
            session["user"] = username
            return redirect(url_for("index"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session["user"], llm_model=translate.MODEL)


@app.route("/api/segment", methods=["POST"])
@login_required
def segment():
    """One spoken segment in -> recognized text, translation and speech out."""
    t_start = time.perf_counter()
    audio_file = request.files.get("audio")
    if audio_file is None:
        return jsonify(error="No audio received"), 400
    design = request.form.get("design", "B").upper()
    try:
        context = json.loads(request.form.get("context", "[]"))
        context = [str(c)[:500] for c in context][-3:]
    except (ValueError, TypeError):
        context = []

    try:
        rec = asr.transcribe(audio_file.read())
        if not rec["text"]:
            return jsonify(empty=True, audio_seconds=rec["audio_seconds"])

        step = translate.design_b if design == "B" else translate.design_a
        tr = step(rec["text"], context)

        mp3, tts_seconds = tts.synthesize(tr["translation"])
    except Exception:  # report the failure to the page instead of hanging
        log.exception("Segment processing failed")
        return jsonify(error="Processing failed on the server"), 500

    timings = {
        "audio_s": round(rec["audio_seconds"], 2),
        "asr_s": round(rec["seconds"], 2),
        "llm_s": round(tr["seconds"], 2),
        "tts_s": round(tts_seconds, 2),
        "server_s": round(time.perf_counter() - t_start, 2),
    }
    log.info("design=%s %s | %s -> %s", design, timings, rec["text"], tr["translation"])
    return jsonify(
        design=design,
        recognized=rec["text"],
        repaired=tr["repaired"],
        translation=tr["translation"],
        audio_b64=base64.b64encode(mp3).decode("ascii"),
        timings=timings,
    )


if __name__ == "__main__":
    db.init_db()
    log.info("Loading NaijaVox model from %s ...", asr.MODEL_DIR)
    t0 = time.perf_counter()
    asr.get_model()
    log.info("Model ready in %.1fs", time.perf_counter() - t0)
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        threaded=True,
    )
