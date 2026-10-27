"""
Adaptive AI encouragement driven by the participant's rep pace.

Instead of one fixed hype line per set, the coach watches how each rep is
going and picks the message - and the moment to say it - to match:

    slowing      A rep takes noticeably longer than the set's usual pace
                 (either a completed rep was slow, or the current rep is
                 stalling mid-movement).
                 -> "Take your time - you can finish this set."
    consistent   The last few reps were all at a steady pace.
                 -> "Great consistency. Keep it going!"
    final_rep    The participant is about to do the last rep of the set.
                 -> "One more - you've got this!"

Each situation is turned into a short spoken line by the OpenAI API on a
background thread (so it never blocks the video frame loop or the
/get_status poll), falling back to canned lines if no API key is configured
or the call fails.

Setup:
    1. pip install openai
    2. Set the OPENAI_API_KEY environment variable.
Override the model via the OPENAI_MODEL env var (defaults to a small, fast,
cheap chat model - swap in whatever's current on your OpenAI account if
you want a newer one).
"""

import os
import random
import statistics
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

SLOWING = "slowing"
CONSISTENT = "consistent"
FINAL_REP = "final_rep"

_FALLBACK_MESSAGES = {
    SLOWING: [
        "Take your time - you can finish this set.",
        "Slow is fine. Stay in control, you've got this.",
        "Breathe, steady it, and keep moving.",
    ],
    CONSISTENT: [
        "Great consistency. Keep it going!",
        "Smooth and steady - that's the rhythm.",
        "Same pace every rep. Perfect, keep it up!",
    ],
    FINAL_REP: [
        "One more - you've got this!",
        "Last rep - push your limits!",
        "Almost there - make this rep count!",
    ],
}

# What the model is told about each situation, so the tone fits the moment.
_SITUATION_PROMPTS = {
    SLOWING: (
        "Their reps are slowing down - they are getting tired. Be calm, patient and "
        "reassuring: tell them it's okay to take their time and that they can still "
        "finish the set. Do NOT pressure them to go faster."
    ),
    CONSISTENT: (
        "They are holding a steady, consistent pace rep after rep. Praise the "
        "consistency specifically and tell them to keep that rhythm going."
    ),
    FINAL_REP: (
        "They are about to do the final rep of the set. Hype them up for one last "
        "strong rep."
    ),
}

# Rotated per call so the generated lines don't all sound the same over a workout.
_COACH_STYLES = [
    "a warm, supportive best friend",
    "a calm, confident veteran coach",
    "an enthusiastic sports commentator",
    "a high-energy personal trainer",
]

_DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# Voice for the Unity avatar (synthesized server-side on request - the
# browser UI keeps using its own speechSynthesis and never calls this).
_TTS_MODEL = os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
_TTS_VOICE = os.environ.get("OPENAI_TTS_VOICE", "coral")
TTS_SAMPLE_RATE = 24000  # OpenAI "pcm" output: 24kHz, 16-bit signed little-endian, mono

# How the avatar should *sound* for each situation.
_VOICE_INSTRUCTIONS = {
    SLOWING: "Speak calmly, warmly and a little slower, like a patient coach reassuring someone who is tired.",
    CONSISTENT: "Speak upbeat and approving, with a steady, confident rhythm.",
    FINAL_REP: "Speak with high energy and excitement, like a coach hyping up the final push.",
}

# --- Pace thresholds -------------------------------------------------------
# Reps needed before we trust a "normal pace" baseline for this set.
_MIN_BASELINE_REPS = 2
# A completed rep counts as slow when it's this much longer than the baseline.
_SLOW_RATIO = 1.35
# A rep still in progress counts as stalling past this ratio (and margin) of baseline.
_STALL_RATIO = 1.6
_STALL_MIN_EXTRA_SEC = 1.5
# "Consistent" = the last N reps all within this fraction of their mean duration.
_CONSISTENT_WINDOW = 3
_CONSISTENT_TOLERANCE = 0.15
# Minimum gap between messages so lines don't talk over each other.
# The final-rep line ignores this - it's the one that matters most.
_COOLDOWN_SEC = 6.0

_client = None
_client_lock = threading.Lock()


def _get_client():
    """Lazily create a single shared OpenAI client, or False if unavailable."""
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                _client = False
            else:
                try:
                    from openai import OpenAI
                    _client = OpenAI()
                except Exception as e:
                    print(f"[Encouragement] OpenAI client unavailable, using fallback lines: {e}")
                    _client = False
    return _client


class EncouragementCoach:
    """
    Watches rep pace each status poll and fires an encouragement line when
    the participant slows down, holds a consistent pace, or reaches the
    final rep of a set.
    """

    def __init__(self, model: str = _DEFAULT_MODEL, enabled: bool = True):
        self.model = model
        self.enabled = enabled
        self.pending = False
        self.message: Optional[str] = None
        self.situation: Optional[str] = None
        self.trigger_id = 0
        self._reset_set_state(set_number=-1)
        self._last_fired_at = 0.0
        self._audio_cache: Dict[int, bytes] = {}
        self._audio_lock = threading.Lock()
        self._tts_disabled = False  # set after a quota/billing error so Unity isn't kept waiting

    def _reset_set_state(self, set_number: int):
        self._set_number = set_number
        self._final_fired = False
        self._consistent_fired = False
        self._slow_fired_for_rep = -1  # rep index (current_reps) we last said "slowing" on

    def reset(self):
        self._reset_set_state(set_number=-1)
        self._last_fired_at = 0.0
        self.pending = False
        self.message = None
        self.situation = None

    def set_enabled(self, enabled: bool):
        """Turn the feature on/off. Disabling also clears any pending message."""
        self.enabled = enabled
        if not enabled:
            self.message = None

    # ------------------------------------------------------------------ #
    # Situation detection
    # ------------------------------------------------------------------ #

    def maybe_trigger(self, *, exercise_name: str, current_reps: int, rep_goal: int,
                      current_set: int, fatigue_level: str = "fresh",
                      rep_durations: Sequence[float] = (),
                      current_rep_elapsed: float = 0.0) -> bool:
        """
        Decide whether the participant's current performance calls for an
        encouragement line, and if so kick off a background request for it.

        Returns True if a new trigger was fired on this call.
        """
        if not self.enabled or rep_goal <= 0:
            return False

        if current_set != self._set_number:
            self._reset_set_state(current_set)

        durations = [d for d in rep_durations if d and d > 0]
        is_final = rep_goal - current_reps == 1
        now = time.time()
        cooling_down = now - self._last_fired_at < _COOLDOWN_SEC

        situation = None
        pace_note = ""

        # 1. Final rep - always takes priority and ignores the cooldown.
        if is_final and not self._final_fired:
            self._final_fired = True
            situation = FINAL_REP

        # 2. Slowing down - at most once per rep.
        elif not cooling_down and self._slow_fired_for_rep != current_reps:
            slow, pace_note = self._detect_slowing(durations, current_rep_elapsed)
            if slow:
                self._slow_fired_for_rep = current_reps
                situation = SLOWING

        # 3. Consistent pace - once per set, and not on top of the final-rep line.
        if (situation is None and not cooling_down and not is_final
                and not self._consistent_fired and self._is_consistent(durations)):
            self._consistent_fired = True
            situation = CONSISTENT
            recent = durations[-_CONSISTENT_WINDOW:]
            pace_note = f"Their last {len(recent)} reps each took about {statistics.mean(recent):.1f}s."

        if situation is None:
            return False

        self._fire(situation, exercise_name, current_reps, rep_goal, fatigue_level, pace_note, now)
        return True

    @staticmethod
    def _detect_slowing(durations: List[float], current_rep_elapsed: float):
        """
        Return (is_slow, pace_note). Checks both a rep stalling right now and
        a just-completed rep that was well below the set's usual pace.
        """
        if len(durations) < _MIN_BASELINE_REPS:
            return False, ""

        # Stalling mid-rep: compare against the median of every completed rep.
        baseline = statistics.median(durations)
        stall_limit = max(baseline * _STALL_RATIO, baseline + _STALL_MIN_EXTRA_SEC)
        if current_rep_elapsed > stall_limit:
            return True, (f"Their current rep has taken {current_rep_elapsed:.1f}s versus "
                          f"a usual {baseline:.1f}s - they are grinding through it right now.")

        # Last completed rep was slow: compare it against the reps before it.
        if len(durations) >= _MIN_BASELINE_REPS + 1:
            earlier = statistics.median(durations[:-1])
            last = durations[-1]
            if last > earlier * _SLOW_RATIO:
                return True, (f"Their last rep took {last:.1f}s versus a usual {earlier:.1f}s.")

        return False, ""

    @staticmethod
    def _is_consistent(durations: List[float]) -> bool:
        if len(durations) < _CONSISTENT_WINDOW:
            return False
        recent = durations[-_CONSISTENT_WINDOW:]
        mean = statistics.mean(recent)
        return all(abs(d - mean) <= mean * _CONSISTENT_TOLERANCE for d in recent)

    # ------------------------------------------------------------------ #
    # Message generation
    # ------------------------------------------------------------------ #

    def _fire(self, situation: str, exercise_name: str, current_reps: int, rep_goal: int,
              fatigue_level: str, pace_note: str, now: float):
        self._last_fired_at = now
        self.pending = True
        self.message = None
        self.situation = situation
        self.trigger_id += 1
        trigger_id = self.trigger_id

        thread = threading.Thread(
            target=self._generate,
            args=(situation, exercise_name, current_reps, rep_goal, fatigue_level,
                  pace_note, trigger_id),
            daemon=True,
        )
        thread.start()

    def _generate(self, situation: str, exercise_name: str, current_reps: int, rep_goal: int,
                  fatigue_level: str, pace_note: str, trigger_id: int):
        message = self._call_openai(situation, exercise_name, current_reps, rep_goal,
                                    fatigue_level, pace_note)
        # Ignore stale results from a superseded trigger (e.g. a newer situation,
        # or the workout stopped/restarted mid-call)
        if trigger_id == self.trigger_id:
            self.message = message
            self.pending = False

    def _call_openai(self, situation: str, exercise_name: str, current_reps: int, rep_goal: int,
                     fatigue_level: str, pace_note: str) -> str:
        fallback = random.choice(_FALLBACK_MESSAGES[situation])
        client = _get_client()
        if not client:
            return fallback

        style = random.choice(_COACH_STYLES)
        try:
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=60,
                temperature=1.0,  # more varied phrasing so it doesn't sound canned rep after rep
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a personal trainer giving live spoken encouragement during "
                            f"a set, in the style of {style}. {_SITUATION_PROMPTS[situation]} "
                            "Reply with ONE short spoken sentence (under 14 words). Punchy and "
                            "specific beats generic. No quotes, no markdown, no emoji, no "
                            "hashtags - this is read aloud by a text-to-speech voice, so write "
                            "it exactly as it should sound spoken."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Exercise: {exercise_name}. Reps done: {current_reps} of {rep_goal}. "
                            f"Fatigue level: {fatigue_level}. {pace_note}"
                        ).strip(),
                    },
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            return text or fallback
        except Exception as e:
            print(f"[Encouragement] OpenAI API call failed, using fallback: {e}")
            return fallback

    # ------------------------------------------------------------------ #
    # Voice (for the Unity avatar)
    # ------------------------------------------------------------------ #

    def get_audio(self, trigger_id: int) -> Optional[bytes]:
        """
        Raw PCM speech (see TTS_SAMPLE_RATE) for the message of `trigger_id`,
        synthesized on first request and cached. Returns None if that trigger
        is stale, its message isn't ready yet, or TTS is unavailable.
        """
        if trigger_id != self.trigger_id or not self.message:
            return None
        message, situation = self.message, self.situation

        with self._audio_lock:
            if trigger_id in self._audio_cache:
                return self._audio_cache[trigger_id]

            client = _get_client()
            if not client or self._tts_disabled:
                return None
            try:
                response = client.audio.speech.create(
                    model=_TTS_MODEL,
                    voice=_TTS_VOICE,
                    input=message,
                    instructions=_VOICE_INSTRUCTIONS.get(situation, ""),
                    response_format="pcm",
                )
                audio = response.content
            except Exception as e:
                print(f"[Encouragement] TTS failed, avatar will show text only: {e}")
                if "insufficient_quota" in str(e):
                    print("[Encouragement] OpenAI quota exhausted - skipping TTS until the server restarts.")
                    self._tts_disabled = True
                return None

            # Only the latest line is ever requested, so don't keep old audio around.
            self._audio_cache = {trigger_id: audio}
            return audio

    def get_status(self) -> Dict[str, Any]:
        return {
            "encouragement_enabled": self.enabled,
            "encouragement_pending": self.pending,
            "encouragement_message": self.message,
            "encouragement_situation": self.situation,
            "encouragement_trigger_id": self.trigger_id,
        }
