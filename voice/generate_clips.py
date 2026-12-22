"""
Generate every encouragement-script line in one voice with Coqui XTTS-v2.

    python -m voice.generate_clips <profile_id>              # clone from sample.wav
    python -m voice.generate_clips _ai --speaker "Name"      # built-in AI speaker

Started by voice/profiles.py from the /voice page. Writes progress to
voice_profiles/<id>/job.json. The first run downloads the XTTS-v2 model
(~1.8 GB); its licence (Coqui Public Model License, non-commercial) must be
accepted by setting COQUI_TOS_AGREED=1, e.g. in .env.

All clips are loudness-matched to the same level, so volume is not a
difference between the human and AI conditions.
"""

import argparse
import os
import sys
import time
import traceback
import wave

import numpy as np

from voice import profiles

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
SAMPLE_RATE = 24000          # XTTS-v2 output rate
TARGET_RMS_DBFS = -20.0      # loudness every clip is matched to
PEAK_LIMIT = 0.97
SEED = 1234                  # same seed per line -> regenerating gives the same delivery
MAX_PAUSE_SEC = 0.35         # longest silence kept inside a line
SILENCE_RMS = 0.01           # 20 ms frames quieter than this count as silence


def _progress(target, **fields):
    path = os.path.join(profiles.PROFILES_DIR, target, "job.json")
    status = profiles._read_json(path, {})
    status.update(fields)
    profiles._write_json(path, status)


def _normalize(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    # Trim near-silent edges (XTTS sometimes leaves a short tail)
    voiced = np.flatnonzero(np.abs(wav) > 0.01)
    if voiced.size:
        pad = int(0.05 * SAMPLE_RATE)
        wav = wav[max(0, voiced[0] - pad): voiced[-1] + pad]
    wav = _cap_pauses(wav)
    rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
    if rms > 0:
        wav = wav * (10 ** (TARGET_RMS_DBFS / 20) / rms)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > PEAK_LIMIT:
        wav = wav * (PEAK_LIMIT / peak)
    return wav


def _cap_pauses(wav: np.ndarray, max_pause_sec: float = MAX_PAUSE_SEC) -> np.ndarray:
    """
    Shorten silences inside a line to at most max_pause_sec. XTTS synthesizes
    each sentence separately and the gap between them varies (0.3-1.2 s), which
    would make one voice sound more hesitant than the other.
    """
    win = int(0.02 * SAMPLE_RATE)
    if wav.size < win * 3:
        return wav
    frames = wav[: wav.size // win * win].reshape(-1, win)
    quiet = np.sqrt(np.mean(frames ** 2, axis=1)) < SILENCE_RMS
    keep = np.ones(len(frames), dtype=bool)
    max_frames = int(max_pause_sec / 0.02)
    run_start = None
    for i, q in enumerate(np.append(quiet, False)):
        if q and run_start is None:
            run_start = i
        elif not q and run_start is not None:
            if i - run_start > max_frames:
                # keep half the allowed pause at each end of the run, drop the middle
                keep[run_start + max_frames // 2: i - (max_frames - max_frames // 2)] = False
            run_start = None
    return np.concatenate([frames[keep].ravel(), wav[frames.size:]])


def _write_wav(path: str, wav: np.ndarray) -> None:
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    tmp = path + ".tmp"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def _load_model():
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    from TTS.api import TTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return TTS(MODEL_NAME).to(device).synthesizer.tts_model


def _conditioning(model, target: str, speaker: str):
    """(gpt_cond_latent, speaker_embedding) for the voice."""
    if target == profiles.AI_ID:
        speakers = model.speaker_manager.speakers
        if speaker not in speakers:
            raise ValueError(f"Unknown XTTS speaker '{speaker}'. Available: {', '.join(sorted(speakers))}")
        s = speakers[speaker]
        return s["gpt_cond_latent"], s["speaker_embedding"]
    return model.get_conditioning_latents(audio_path=[profiles.sample_path(target)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("--speaker", default=profiles.DEFAULT_AI_SPEAKER)
    args = parser.parse_args()
    target = args.target

    script = profiles.load_script()
    lines = profiles.script_lines(script)
    clips_dir = os.path.join(profiles.PROFILES_DIR, target, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    manifest_path = os.path.join(clips_dir, "manifest.json")

    try:
        import torch
        _progress(target, state="running", done=0, total=len(lines),
                  message="Loading the XTTS-v2 model (the first run downloads ~1.8 GB)...")
        model = _load_model()

        _progress(target, message="Analysing the voice...")
        gpt_cond_latent, speaker_embedding = _conditioning(model, target, args.speaker)

        manifest = {}  # rebuilt from scratch: lines removed from the script drop out
        for i, line in enumerate(lines):
            _progress(target, done=i, message=f'Generating "{line["text"]}"')
            torch.manual_seed(SEED)
            started = time.time()
            out = model.inference(line["text"], script["language"], gpt_cond_latent, speaker_embedding,
                                  temperature=0.7, enable_text_splitting=True)
            _write_wav(os.path.join(clips_dir, f"{line['id']}.wav"), _normalize(out["wav"]))
            manifest[line["id"]] = line["text"]
            profiles._write_json(manifest_path, manifest)
            print(f"[voice] {target} {line['id']}: {time.time() - started:.1f}s", flush=True)

        _progress(target, state="done", done=len(lines), message="All clips ready", finished_at=time.time())
    except Exception as e:
        traceback.print_exc()
        _progress(target, state="error", error=f"{type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
