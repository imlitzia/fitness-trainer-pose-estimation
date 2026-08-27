"""
AI-generated encouragement when a set is almost finished.

Detects the "last rep of the set" moment and asks the OpenAI API for a
short, spoken-style hype line. The call runs on a background thread so it
never blocks the video frame loop or the /get_status poll, and falls back
to a canned message if no API key is configured or the call fails.

Setup:
    1. pip install openai
    2. Set the OPENAI_API_KEY environment variable.
Override the model via the OPENAI_MODEL env var (defaults to a small, fast,
cheap chat model - swap in whatever's current on your OpenAI account if
you want a newer one).
"""

import os
import random
import threading
from typing import Any, Dict, Optional

_FALLBACK_MESSAGES = [
    "Last rep - push your limits!",
    "One more! Dig deep, you've got this!",
    "Almost there - make this rep count!",
    "This is where champions are made - finish strong!",
]

# Rotated per call so the generated lines don't all sound the same over a workout.
_COACH_STYLES = [
    "a high-energy drill sergeant",
    "a warm, supportive best friend",
    "a hype-man at a concert",
    "a calm, confident veteran coach",
    "an enthusiastic sports commentator",
]

_DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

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
    Tracks set progress and produces one AI encouragement line per set,
    triggered the moment the user starts the final rep of that set.
    """

    def __init__(self, model: str = _DEFAULT_MODEL, enabled: bool = True):
        self.model = model
        self.enabled = enabled
        self._triggered_for_set = -1
        self.pending = False
        self.message: Optional[str] = None
        self.trigger_id = 0

    def reset(self):
        self._triggered_for_set = -1
        self.pending = False
        self.message = None

    def set_enabled(self, enabled: bool):
        """Turn the feature on/off. Disabling also clears any pending message."""
        self.enabled = enabled
        if not enabled:
            self.message = None

    def maybe_trigger(self, *, exercise_name: str, current_reps: int, rep_goal: int,
                       current_set: int, fatigue_level: str = "fresh") -> bool:
        """
        Check whether the user has just started the last rep of the current
        set, and if so, kick off a background OpenAI request for a hype line.

        Returns True if a new trigger was fired on this call.
        """
        if not self.enabled:
            return False
        if rep_goal <= 0 or self.pending:
            return False
        if self._triggered_for_set == current_set:
            return False
        if rep_goal - current_reps != 1:
            return False

        self._triggered_for_set = current_set
        self.pending = True
        self.trigger_id += 1
        trigger_id = self.trigger_id

        thread = threading.Thread(
            target=self._generate,
            args=(exercise_name, rep_goal, fatigue_level, trigger_id),
            daemon=True,
        )
        thread.start()
        return True

    def _generate(self, exercise_name: str, rep_goal: int, fatigue_level: str, trigger_id: int):
        message = self._call_openai(exercise_name, rep_goal, fatigue_level)
        # Ignore stale results from a superseded trigger (e.g. workout stopped/restarted mid-call)
        if trigger_id == self.trigger_id:
            self.message = message
            self.pending = False

    def _call_openai(self, exercise_name: str, rep_goal: int, fatigue_level: str) -> str:
        client = _get_client()
        if not client:
            return random.choice(_FALLBACK_MESSAGES)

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
                            "You are a personal trainer hyping someone up for the final rep of a "
                            f"set, in the style of {style}. Reply with ONE short spoken sentence "
                            "(under 14 words). Punchy and specific beats generic - reference the "
                            "exercise or their fatigue if it fits naturally. No quotes, no markdown, "
                            "no emoji, no hashtags - this is read aloud by a text-to-speech voice, "
                            "so write it exactly as it should sound spoken."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Exercise: {exercise_name}. About to do rep {rep_goal} of {rep_goal} "
                            f"(the last rep of the set). Current fatigue level: {fatigue_level}."
                        ),
                    },
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            return text or random.choice(_FALLBACK_MESSAGES)
        except Exception as e:
            print(f"[Encouragement] OpenAI API call failed, using fallback: {e}")
            return random.choice(_FALLBACK_MESSAGES)

    def get_status(self) -> Dict[str, Any]:
        return {
            "encouragement_enabled": self.enabled,
            "encouragement_pending": self.pending,
            "encouragement_message": self.message,
            "encouragement_trigger_id": self.trigger_id,
        }
