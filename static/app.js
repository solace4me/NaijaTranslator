// NaijaTranslator front end.
// Listens to the microphone, cuts speech into segments at pauses (simple
// energy-based voice activity detection), sends each segment as a WAV file
// to the server, shows the transcript and plays translations in order.
(() => {
  "use strict";

  // ---- Tunable settings ----
  const SILENCE_MS = 700;       // pause length that ends a segment
  const MIN_SPEECH_MS = 400;    // ignore blips shorter than this
  const MAX_SEGMENT_MS = 15000; // force a cut on very long speech
  const PREROLL_MS = 300;       // audio kept from just before speech starts
  const CALIBRATE_MS = 800;     // measure background noise at start
  const TARGET_RATE = 16000;    // sample rate sent to the server
  const CONTEXT_SEGMENTS = 3;   // earlier sentences sent as context

  const $ = (id) => document.getElementById(id);
  const ui = {
    start: $("start"), stop: $("stop"), save: $("save"), timings: $("timings"),
    design: $("design"), status: $("status"), transcript: $("transcript"),
  };

  let audioCtx, stream, sourceNode, processor;
  let running = false;
  let state = "idle";             // idle | speaking
  let threshold = 0.02;
  let calib = null;               // {until, sum, n}
  let preroll = [];               // recent buffers before speech
  let prerollSamples = 0;
  let segBuffers = [];
  let speechStart = 0, lastVoice = 0;

  let nextSeq = 1;
  const segments = [];            // all segment records (for save / CSV)
  const results = new Map();      // seq -> record awaiting playback
  let playSeq = 1;                // next segment to play
  let currentAudio = null;

  // ---------- UI helpers ----------
  function setStatus(text, cls) {
    ui.status.textContent = text;
    ui.status.className = "status " + cls;
  }
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function addRow(rec) {
    const row = el("article", "segment pending");
    row.append(el("div", "seg-head", `#${rec.seq} · ${rec.time} · Design ${rec.design}`));
    rec.ui = {
      row,
      recognized: row.appendChild(el("p", "source", "Processing…")),
      repaired: row.appendChild(el("p", "repaired")),
      translation: row.appendChild(el("p", "translation")),
      meta: row.appendChild(el("div", "meta")),
    };
    ui.transcript.append(row);
    ui.transcript.scrollTop = ui.transcript.scrollHeight;
  }
  function fillRow(rec) {
    const u = rec.ui;
    u.row.classList.remove("pending");
    if (rec.status === "error") {
      u.row.classList.add("failed");
      u.recognized.textContent = rec.error || "Failed";
      return;
    }
    if (rec.status === "empty") {
      u.row.classList.add("empty");
      u.recognized.textContent = "(no speech recognized)";
      return;
    }
    u.recognized.textContent = "Heard: " + rec.recognized;
    if (rec.repaired) u.repaired.textContent = "Repaired: " + rec.repaired;
    u.translation.textContent = "English: " + rec.translation;
    updateMeta(rec);
  }
  function updateMeta(rec) {
    const t = rec.timings || {};
    let s = `speech recognition ${t.asr_s}s · LLM ${t.llm_s}s · TTS ${t.tts_s}s · server ${t.server_s}s`;
    if (rec.latency != null) s += ` · end of speech → audio ${rec.latency.toFixed(2)}s`;
    rec.ui.meta.textContent = s;
  }

  // ---------- Audio capture & segmentation ----------
  async function start() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      setStatus("Microphone access was blocked: " + err.message, "error");
      return;
    }
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    sourceNode = audioCtx.createMediaStreamSource(stream);
    processor = audioCtx.createScriptProcessor(2048, 1, 1);
    processor.onaudioprocess = onAudio;
    sourceNode.connect(processor);
    processor.connect(audioCtx.destination); // required for the node to run (outputs silence)

    running = true;
    state = "idle";
    preroll = []; prerollSamples = 0; segBuffers = [];
    calib = { until: performance.now() + CALIBRATE_MS, sum: 0, n: 0 };
    ui.start.disabled = true; ui.stop.disabled = false; ui.design.disabled = true;
    setStatus("Calibrating… stay quiet for a moment.", "busy");
  }

  function stop() {
    running = false;
    if (processor) { processor.disconnect(); processor.onaudioprocess = null; }
    if (sourceNode) sourceNode.disconnect();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close();
    processor = sourceNode = stream = audioCtx = null;
    if (currentAudio) { currentAudio.pause(); currentAudio = null; }
    // Skip playback of anything still queued or in flight.
    playSeq = nextSeq;
    results.clear();
    ui.start.disabled = false; ui.stop.disabled = true; ui.design.disabled = false;
    setStatus("Stopped. Your transcript is kept below.", "idle");
  }

  function rms(buf) {
    let s = 0;
    for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
    return Math.sqrt(s / buf.length);
  }

  function onAudio(e) {
    if (!running) return;
    const buf = new Float32Array(e.inputBuffer.getChannelData(0));
    const now = performance.now();
    const level = rms(buf);

    if (calib) {
      calib.sum += level; calib.n += 1;
      if (now >= calib.until) {
        const noise = calib.sum / Math.max(calib.n, 1);
        threshold = Math.max(0.012, noise * 3);
        calib = null;
        setStatus("Listening…", "listening");
      }
      return;
    }

    // Half-duplex: ignore the mic while a translation is playing.
    if (currentAudio) return;

    const rate = audioCtx.sampleRate;
    if (state === "idle") {
      preroll.push(buf); prerollSamples += buf.length;
      while (prerollSamples > (PREROLL_MS / 1000) * rate && preroll.length > 1) {
        prerollSamples -= preroll.shift().length;
      }
      if (level > threshold) {
        state = "speaking";
        segBuffers = preroll.slice();
        preroll = []; prerollSamples = 0;
        speechStart = lastVoice = now;
        setStatus("Hearing you…", "speaking");
      }
      return;
    }

    // state === "speaking"
    segBuffers.push(buf);
    if (level > threshold) lastVoice = now;
    const silentFor = now - lastVoice;
    if (silentFor >= SILENCE_MS || now - speechStart >= MAX_SEGMENT_MS) {
      const voiced = lastVoice - speechStart;
      const buffers = segBuffers;
      segBuffers = []; state = "idle";
      setStatus("Listening…", "listening");
      if (voiced >= MIN_SPEECH_MS) {
        sendSegment(buffers, rate, lastVoice);
      }
    }
  }

  // ---------- WAV encoding ----------
  function mergeAndResample(buffers, fromRate, toRate) {
    const total = buffers.reduce((n, b) => n + b.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    for (const b of buffers) { merged.set(b, off); off += b.length; }
    if (fromRate === toRate) return merged;
    const ratio = fromRate / toRate;
    const out = new Float32Array(Math.floor(total / ratio));
    for (let i = 0; i < out.length; i++) {
      const pos = i * ratio, i0 = Math.floor(pos), frac = pos - i0;
      const a = merged[i0], b = merged[Math.min(i0 + 1, total - 1)];
      out[i] = a + (b - a) * frac;
    }
    return out;
  }
  function encodeWav(samples, rate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const v = new DataView(buffer);
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
    str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, "data"); v.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  // ---------- Server round trip ----------
  function recentContext() {
    return segments
      .filter((s) => s.status === "ok")
      .slice(-CONTEXT_SEGMENTS)
      .map((s) => s.repaired || s.recognized);
  }

  async function sendSegment(buffers, rate, speechEnd) {
    const rec = {
      seq: nextSeq++,
      time: new Date().toLocaleTimeString(),
      design: ui.design.value,
      speechEnd,
      status: "pending",
      latency: null,
    };
    segments.push(rec);
    addRow(rec);
    ui.save.disabled = false; ui.timings.disabled = false;

    const wav = encodeWav(mergeAndResample(buffers, rate, TARGET_RATE), TARGET_RATE);
    const form = new FormData();
    form.append("audio", wav, `segment-${rec.seq}.wav`);
    form.append("design", rec.design);
    form.append("context", JSON.stringify(recentContext()));

    try {
      const resp = await fetch("/api/segment", { method: "POST", body: form });
      if (resp.status === 401) { window.location = "/login"; return; }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `Server error ${resp.status}`);
      if (data.empty) {
        rec.status = "empty";
      } else {
        Object.assign(rec, {
          status: "ok",
          recognized: data.recognized,
          repaired: data.repaired,
          translation: data.translation,
          timings: data.timings,
          audioB64: data.audio_b64,
        });
      }
    } catch (err) {
      rec.status = "error";
      rec.error = "Failed: " + err.message;
    }
    fillRow(rec);
    results.set(rec.seq, rec);
    playNext();
  }

  // ---------- Ordered playback ----------
  function playNext() {
    if (currentAudio) return;
    while (results.has(playSeq)) {
      const rec = results.get(playSeq);
      results.delete(playSeq);
      playSeq++;
      if (rec.status !== "ok" || !rec.audioB64) continue; // nothing to play
      if (!running) continue;                              // stopped: don't play
      const audio = new Audio("data:audio/mpeg;base64," + rec.audioB64);
      currentAudio = audio;
      setStatus("Playing translation…", "busy");
      audio.addEventListener("playing", () => {
        if (rec.latency == null) {
          rec.latency = (performance.now() - rec.speechEnd) / 1000;
          updateMeta(rec);
        }
      }, { once: true });
      const done = () => {
        if (currentAudio === audio) currentAudio = null;
        if (running) setStatus("Listening…", "listening");
        playNext();
      };
      audio.addEventListener("ended", done, { once: true });
      audio.addEventListener("error", done, { once: true });
      audio.play().catch(done);
      return;
    }
  }

  // ---------- Downloads ----------
  function download(filename, text, type) {
    const blob = new Blob([text], { type });
    const a = el("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  function stamp() {
    return new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  }
  function saveTranscript() {
    const lines = [
      "NaijaTranslator transcript",
      `Saved: ${new Date().toLocaleString()}`,
      "Source: Yoruba / English / Nigerian Pidgin (mixed)    Target: English",
      `LLM: ${window.LLM_MODEL}`,
      "",
    ];
    for (const s of segments) {
      lines.push(`[${s.seq}] ${s.time}  (Design ${s.design})`);
      if (s.status === "ok") {
        lines.push(`SOURCE (recognized): ${s.recognized}`);
        if (s.repaired) lines.push(`SOURCE (repaired):   ${s.repaired}`);
        lines.push(`ENGLISH:             ${s.translation}`);
      } else if (s.status === "empty") {
        lines.push("(no speech recognized)");
      } else if (s.status === "error") {
        lines.push(`(${s.error})`);
      } else {
        lines.push("(still processing when saved)");
      }
      lines.push("");
    }
    download(`transcript-${stamp()}.txt`, lines.join("\n"), "text/plain;charset=utf-8");
  }
  function saveTimings() {
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [["seq", "design", "status", "audio_s", "asr_s", "llm_s", "tts_s", "server_s",
                   "end_of_speech_to_audio_s", "recognized", "repaired", "translation"].join(",")];
    for (const s of segments) {
      const t = s.timings || {};
      rows.push([s.seq, s.design, s.status, t.audio_s, t.asr_s, t.llm_s, t.tts_s, t.server_s,
                 s.latency != null ? s.latency.toFixed(2) : "",
                 q(s.recognized), q(s.repaired), q(s.translation)].join(","));
    }
    download(`timings-${stamp()}.csv`, "﻿" + rows.join("\n"), "text/csv;charset=utf-8");
  }

  ui.start.addEventListener("click", start);
  ui.stop.addEventListener("click", stop);
  ui.save.addEventListener("click", saveTranscript);
  ui.timings.addEventListener("click", saveTimings);
})();
