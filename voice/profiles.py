"""
Voice profiles, the fixed encouragement script and the generated clips.

Two experimental conditions say the same scripted lines in different voices:

    human   A voice cloned (XTTS-v2, locally) from a recording of a person the
            participant knows. Recorded on the /voice page.
    ai      One of XTTS-v2's built-in synthetic speakers. Same engine, so the
            only difference between the conditions is whose voice it is.

Layout on disk (voice_profiles/ is gitignored: recordings are personal data):

    voice_profiles/
        settings.json                 condition, active profile, AI speaker
        <profile_id>/
            meta.json                 name, relationship, consent time, ...
            sample.wav                the recording (mono 16-bit PCM)
            job.json                  progress of the last clip generation
            clips/<phrase_id>.wav     one clip per script line
            clips/manifest.json       phrase_id -> text it was generated from
        _ai/                          the AI voice (no sample.wav)
            clips/...
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILES_DIR = os.path.join(ROOT, "voice_profiles")
SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encouragement_script.yaml")

AI_ID = "_ai"
CONDITIONS = ("human", "ai")

# A few of XTTS-v2's built-in speakers. Pick one that matches the recorded
# person's gender/age so that is not a confound between the conditions.
AI_SPEAKERS = {
    "female": ["Claribel Dervla", "Daisy Studious", "Gracie Wise", "Ana Florence", "Sofia Hellen"],
    "male": ["Andrew Chipper", "Craig Gutsy", "Damien Black", "Viktor Eka", "Dionisio Schuyler"],
}
DEFAULT_AI_SPEAKER = "Claribel Dervla"

MIN_SAMPLE_SEC = 6.0
MAX_SAMPLE_BYTES = 20 * 1024 * 1024

_ID_RE = re.compile(r"^[a-f0-9]{12}$")
_lock = threading.Lock()
_jobs: Dict[str, subprocess.Popen] = {}


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _read_json(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

_script_cache: Dict[str, Any] = {"mtime": None, "script": None}


def load_script() -> Dict[str, Any]:
    """The encouragement script: {'language': str, 'states': {state: {'description', 'lines': [...]}}}."""
    mtime = os.path.getmtime(SCRIPT_PATH)
    if _script_cache["mtime"] != mtime:
        with open(SCRIPT_PATH, "r", encoding="utf-8") as f:
            script = yaml.safe_load(f) or {}
        script.setdefault("language", "en")
        script.setdefault("states", {})
        _script_cache.update(mtime=mtime, script=script)
    return _script_cache["script"]


def script_lines(script: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every line of the script, each with its state: [{'id', 'text', 'state', 'remaining'?}]."""
    script = script or load_script()
    lines = []
    for state, spec in script["states"].items():
        for line in spec.get("lines", []):
            lines.append({**line, "state": state})
    return lines


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _settings_path() -> str:
    return os.path.join(PROFILES_DIR, "settings.json")


def get_settings() -> Dict[str, Any]:
    s = _read_json(_settings_path(), {})
    s.setdefault("condition", "ai")
    s.setdefault("active_profile", None)
    s.setdefault("ai_speaker", DEFAULT_AI_SPEAKER)
    if s["active_profile"] and not _profile_exists(s["active_profile"]):
        s["active_profile"] = None
    return s


def update_settings(**changes) -> Dict[str, Any]:
    with _lock:
        s = get_settings()
        if "condition" in changes:
            if changes["condition"] not in CONDITIONS:
                raise ValueError(f"condition must be one of {CONDITIONS}")
            s["condition"] = changes["condition"]
        if "active_profile" in changes:
            pid = changes["active_profile"]
            if pid is not None and not _profile_exists(pid):
                raise ValueError("No such voice profile")
            s["active_profile"] = pid
        if "ai_speaker" in changes:
            speaker = str(changes["ai_speaker"]).strip()
            if not speaker:
                raise ValueError("AI speaker name is empty")
            if speaker != s["ai_speaker"]:
                s["ai_speaker"] = speaker
                # The old AI clips are in the old speaker's voice
                shutil.rmtree(os.path.join(_dir(AI_ID), "clips"), ignore_errors=True)
        _write_json(_settings_path(), s)
        return s


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def valid_target(target: str) -> bool:
    return target == AI_ID or bool(_ID_RE.match(target or ""))


def _dir(target: str) -> str:
    if not valid_target(target):
        raise ValueError("Invalid voice id")
    return os.path.join(PROFILES_DIR, target)


def _profile_exists(pid: str) -> bool:
    return pid != AI_ID and valid_target(pid) and os.path.isfile(os.path.join(_dir(pid), "meta.json"))


def sample_path(pid: str) -> str:
    return os.path.join(_dir(pid), "sample.wav")


def clip_path(target: str, phrase_id: str) -> Optional[str]:
    """Path of a generated, up-to-date clip, or None."""
    if not re.match(r"^[A-Za-z0-9_\-]+$", phrase_id or ""):
        return None
    manifest = _read_json(os.path.join(_dir(target), "clips", "manifest.json"), {})
    current = {l["id"]: l["text"] for l in script_lines()}
    if phrase_id not in current or manifest.get(phrase_id) != current[phrase_id]:
        return None
    path = os.path.join(_dir(target), "clips", f"{phrase_id}.wav")
    return path if os.path.isfile(path) else None


def clip_status(target: str) -> Dict[str, Any]:
    """How many script lines have an up-to-date clip for this voice."""
    lines = script_lines()
    manifest = _read_json(os.path.join(_dir(target), "clips", "manifest.json"), {})
    ready = [l["id"] for l in lines
             if manifest.get(l["id"]) == l["text"]
             and os.path.isfile(os.path.join(_dir(target), "clips", f"{l['id']}.wav"))]
    return {"ready": len(ready), "total": len(lines), "complete": len(ready) == len(lines) > 0,
            "ready_ids": ready}


def create_profile(name: str, relationship: str, wav_bytes: bytes, consent: bool) -> Dict[str, Any]:
    name = (name or "").strip()[:80]
    if not name:
        raise ValueError("Enter the person's name")
    if not consent:
        raise ValueError("Consent from the person whose voice this is is required")
    if len(wav_bytes) > MAX_SAMPLE_BYTES:
        raise ValueError("Recording is too large (max 20 MB)")
    duration = wav_duration(wav_bytes)
    if duration < MIN_SAMPLE_SEC:
        raise ValueError(f"Recording is {duration:.1f}s long; at least {MIN_SAMPLE_SEC:.0f}s is needed")

    pid = uuid.uuid4().hex[:12]
    d = _dir(pid)
    os.makedirs(d)
    with open(os.path.join(d, "sample.wav"), "wb") as f:
        f.write(wav_bytes)
    meta = {
        "id": pid,
        "name": name,
        "relationship": (relationship or "").strip()[:80],
        "sample_sec": round(duration, 1),
        "consent_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json(os.path.join(d, "meta.json"), meta)
    if not get_settings()["active_profile"]:
        update_settings(active_profile=pid)
    return meta


def delete_profile(pid: str) -> None:
    if not _profile_exists(pid):
        raise ValueError("No such voice profile")
    stop_job(pid)
    shutil.rmtree(_dir(pid))
    if get_settings()["active_profile"] == pid:
        update_settings(active_profile=None)


def list_profiles() -> List[Dict[str, Any]]:
    if not os.path.isdir(PROFILES_DIR):
        return []
    out = []
    for pid in sorted(os.listdir(PROFILES_DIR)):
        if not _profile_exists(pid):
            continue
        meta = _read_json(os.path.join(_dir(pid), "meta.json"), {})
        out.append({**meta, "clips": clip_status(pid), "job": job_status(pid)})
    out.sort(key=lambda m: m.get("created_at", ""))
    return out


def get_profile(pid: str) -> Optional[Dict[str, Any]]:
    if not _profile_exists(pid):
        return None
    return _read_json(os.path.join(_dir(pid), "meta.json"), None)


def wav_duration(wav_bytes: bytes) -> float:
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_bytes)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError) as e:
        raise ValueError(f"Not a valid WAV file ({e})" if str(e) else "Not a valid WAV file")


# ---------------------------------------------------------------------------
# Clip generation. Runs voice/generate_clips.py in a subprocess with its own
# Python environment (venv-tts): Coqui TTS pulls in torch and a protobuf major
# that MediaPipe can't import, so the two can't share the app's venv.
# ---------------------------------------------------------------------------

_xtts_ok: Dict[str, bool] = {}


def xtts_python() -> str:
    """Interpreter that has Coqui TTS: $XTTS_PYTHON, else ./venv-tts, else this one."""
    configured = os.environ.get("XTTS_PYTHON")
    if configured:
        return configured
    for rel in (("venv-tts", "Scripts", "python.exe"), ("venv-tts", "bin", "python")):
        path = os.path.join(ROOT, *rel)
        if os.path.isfile(path):
            return path
    return sys.executable


def xtts_installed() -> bool:
    python = xtts_python()
    if python not in _xtts_ok:
        try:
            result = subprocess.run(
                [python, "-c", "import importlib.util,sys; sys.exit(importlib.util.find_spec('TTS') is None)"],
                capture_output=True, timeout=60)
            ok = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if not ok:
            return False  # not cached, so installing it later works without a restart
        _xtts_ok[python] = True
    return True


def job_status(target: str) -> Dict[str, Any]:
    status = _read_json(os.path.join(_dir(target), "job.json"), {"state": "idle"})
    proc = _jobs.get(target)
    if status.get("state") == "running" and (proc is None or proc.poll() is not None):
        # Process ended without writing its final state (crashed or killed)
        status = {**status, "state": "error",
                  "error": status.get("error") or "Generation stopped unexpectedly. See the server console."}
    return status


def start_job(target: str) -> Dict[str, Any]:
    if target != AI_ID and not _profile_exists(target):
        raise ValueError("No such voice profile")
    if not xtts_installed():
        raise RuntimeError("Coqui TTS is not installed. See README: Voice cloning setup (venv-tts)")
    with _lock:
        proc = _jobs.get(target)
        if proc is not None and proc.poll() is None:
            raise RuntimeError("Clips are already being generated for this voice")
        if any(p.poll() is None for p in _jobs.values()):
            raise RuntimeError("Another voice is being generated. Wait for it to finish.")

        args = [xtts_python(), "-m", "voice.generate_clips", target]
        if target == AI_ID:
            args += ["--speaker", get_settings()["ai_speaker"]]
        _write_json(os.path.join(_dir(target), "job.json"),
                    {"state": "running", "done": 0, "total": len(script_lines()),
                     "message": "Starting...", "started_at": time.time()})

        env = dict(os.environ)
        # app.py pins these to 1 for MediaPipe; XTTS on CPU needs every core it can get
        for key in ("OMP_NUM_THREADS", "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
            env.pop(key, None)
        env["PYTHONIOENCODING"] = "utf-8"
        _jobs[target] = subprocess.Popen(args, cwd=ROOT, env=env)
    return job_status(target)


def stop_job(target: str) -> None:
    proc = _jobs.pop(target, None)
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# What the coach plays
# ---------------------------------------------------------------------------

def resolve_voice() -> Dict[str, Any]:
    """
    The voice the current condition uses: {'condition', 'target', 'label', 'clips'}.
    target is None in the human condition when no profile is selected.
    """
    s = get_settings()
    if s["condition"] == "human":
        pid = s["active_profile"]
        prof = get_profile(pid) if pid else None
        return {
            "condition": "human",
            "target": pid if prof else None,
            "label": prof["name"] if prof else "no voice selected",
            "clips": clip_status(pid) if prof else {"ready": 0, "total": len(script_lines()), "complete": False},
        }
    return {"condition": "ai", "target": AI_ID, "label": s["ai_speaker"], "clips": clip_status(AI_ID)}
