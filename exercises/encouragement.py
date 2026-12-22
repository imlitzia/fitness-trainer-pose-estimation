"""
Fatigue-aware encouragement.

Instead of playing the same line at a predetermined rep, the coach looks at
how the participant is actually performing and picks one of four states:

    performing_well    Steady pace and no fatigue signs (once per set, after
                       the baseline reps).        "Great pace! Keep pushing!"
    slowing_down       Reps getting slower, or fatigue building.
                                                  "Take your time. Control the movement."
    struggling_final   In the last two reps and struggling (high fatigue, or a
                       slow or stalling rep).     "You're almost there. One more!"
    set_complete       The set's rep goal was reached.
                                                  "Excellent work. You finished strong!"

"Fatigue" comes from FatigueDetector (rep velocity, range of motion,
shakiness and pauses compared with the set's first reps, optionally blended
with facial fatigue) plus the rep pace measured here.

The words come from the fixed script in voice/encouragement_script.yaml, so
the human-voice and AI-voice conditions say exactly the same thing; app.py
picks the pre-generated clip for the active condition.
"""

import statistics
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

PERFORMING_WELL = "performing_well"
SLOWING_DOWN = "slowing_down"
STRUGGLING_FINAL = "struggling_final"
SET_COMPLETE = "set_complete"
STATES = (PERFORMING_WELL, SLOWING_DOWN, STRUGGLING_FINAL, SET_COMPLETE)

# --- Thresholds ------------------------------------------------------------
# Reps needed before the pace has a baseline to compare against.
_MIN_BASELINE_REPS = 2
# A completed rep counts as slow when it's this much longer than the earlier reps.
_SLOW_RATIO = 1.35
# A rep still in progress counts as stalling past this ratio (and margin) of baseline.
_STALL_RATIO = 1.6
_STALL_MIN_EXTRA_SEC = 1.5
# "Steady" = the last N reps all within this fraction of their mean duration.
_STEADY_WINDOW = 3
_STEADY_TOLERANCE = 0.15
# Rep velocity (deg/s) relative to the set's first reps.
_VELOCITY_WELL = 0.92      # at or above: still moving at full speed
_VELOCITY_SLOW = 0.85      # below: clearly slower
# The last N reps of a set count as the "final reps".
_FINAL_ZONE = 2
# Minimum gap between lines so they never talk over each other. Lines about
# the final reps and the end of the set use a shorter gap: they matter most.
_COOLDOWN_SEC = 6.0
_FINAL_COOLDOWN_SEC = 2.5

_FATIGUED_LEVELS = ("high", "critical")


class EncouragementCoach:
    """
    Call maybe_trigger() on every status poll, and on_set_complete() when a set
    ends. When a state calls for a line, the coach picks it from the script
    and exposes it through get_status() under a new trigger id.
    """

    def __init__(self, script_lines: Callable[[], List[Dict[str, Any]]], enabled: bool = True):
        """
        script_lines: returns the script's lines, [{'id', 'text', 'state', 'remaining'?}],
                      re-read on each trigger so edits apply without a restart.
        """
        self._script_lines = script_lines
        self.enabled = enabled
        self.on_fire: Optional[Callable[[Dict[str, Any]], None]] = None
        self._lock = threading.Lock()
        self.trigger_id = 0
        self.message: Optional[str] = None
        self.situation: Optional[str] = None
        self.phrase_id: Optional[str] = None
        self.reason: str = ""
        self._line_turn: Dict[str, int] = {}
        self._reset_set_state(set_number=-1)
        self._last_fired_at = 0.0

    def _reset_set_state(self, set_number: int):
        self._set_number = set_number
        self._well_fired = False
        self._final_fired_for: set = set()   # remaining-rep counts already encouraged
        self._slow_fired_for_rep = -1        # rep index (current_reps) we last said "slowing" on

    def reset(self):
        with self._lock:
            self._reset_set_state(set_number=-1)
            # Every workout starts the line rotation over, so a session in the human
            # condition and one in the AI condition hear the same wording in the same order
            self._line_turn = {}
            self._last_fired_at = 0.0
            self.message = None
            self.situation = None
            self.phrase_id = None
            self.reason = ""

    def set_enabled(self, enabled: bool):
        """Turn the feature on/off. Disabling also clears the current line."""
        self.enabled = enabled
        if not enabled:
            self.message = None

    # ------------------------------------------------------------------ #
    # State detection
    # ------------------------------------------------------------------ #

    def maybe_trigger(self, *, current_reps: int, rep_goal: int, current_set: int,
                      fatigue_score: int = 100, fatigue_level: str = "fresh",
                      fatigue_signals: Optional[Dict[str, Any]] = None,
                      rep_durations: Sequence[float] = (),
                      current_rep_elapsed: float = 0.0) -> bool:
        """
        Decide whether the participant's current performance calls for a line.
        Returns True if a new line was triggered on this call.
        """
        if not self.enabled or rep_goal <= 0:
            return False

        with self._lock:
            if current_set != self._set_number:
                self._reset_set_state(current_set)

            durations = [d for d in rep_durations if d and d > 0]
            remaining = rep_goal - current_reps
            in_final_zone = 1 <= remaining <= min(_FINAL_ZONE, rep_goal - 1)
            vel_ratio = _velocity_ratio(fatigue_signals)
            now = time.time()
            since_last = now - self._last_fired_at

            pace_slow, pace_note = _detect_slowing(durations, current_rep_elapsed)
            fatigued = fatigue_level in _FATIGUED_LEVELS

            state, reason = None, ""

            # 1. Struggling with the final reps
            if (in_final_zone and remaining not in self._final_fired_for
                    and since_last >= _FINAL_COOLDOWN_SEC and (fatigued or pace_slow)):
                self._final_fired_for.add(remaining)
                state = STRUGGLING_FINAL
                reason = pace_note or f"fatigue {fatigue_level} ({fatigue_score}%)"

            # 2. Slowing down - at most once per rep
            elif (since_last >= _COOLDOWN_SEC and not in_final_zone
                    and self._slow_fired_for_rep != current_reps):
                if pace_slow:
                    reason = pace_note
                elif fatigue_level == "moderate" or fatigued:
                    reason = f"fatigue {fatigue_level} ({fatigue_score}%)"
                elif vel_ratio is not None and vel_ratio < _VELOCITY_SLOW:
                    reason = f"rep velocity at {vel_ratio:.0%} of the first reps"
                if reason:
                    self._slow_fired_for_rep = current_reps
                    state = SLOWING_DOWN

            # 3. Performing well - once per set
            if (state is None and since_last >= _COOLDOWN_SEC and not in_final_zone
                    and not self._well_fired and current_reps >= _STEADY_WINDOW
                    and fatigue_level in ("fresh", "warming_up") and not pace_slow
                    and _is_steady(durations)
                    and (vel_ratio is None or vel_ratio >= _VELOCITY_WELL)):
                self._well_fired = True
                state = PERFORMING_WELL
                recent = durations[-_STEADY_WINDOW:]
                reason = f"last {len(recent)} reps at {statistics.mean(recent):.1f}s each, fatigue {fatigue_score}%"

            if state is None:
                return False
            self._fire(state, reason, now, remaining=remaining, set_number=current_set,
                       rep=current_reps, fatigue_score=fatigue_score, fatigue_level=fatigue_level,
                       velocity_ratio=vel_ratio)
            return True

    def on_set_complete(self, *, set_number: int, fatigue_score: int = 100,
                        fatigue_level: str = "fresh", reps: int = 0):
        """The set's rep goal was just reached (called from the frame loop)."""
        if not self.enabled:
            return
        with self._lock:
            self._fire(SET_COMPLETE, f"set {set_number} done", time.time(), remaining=0,
                       set_number=set_number, rep=reps, fatigue_score=fatigue_score,
                       fatigue_level=fatigue_level, velocity_ratio=None)
            # The next poll belongs to the next set; don't let it re-fire this one's lines
            self._reset_set_state(set_number + 1)

    # ------------------------------------------------------------------ #
    # Picking the line
    # ------------------------------------------------------------------ #

    def _pick_line(self, state: str, remaining: int) -> Optional[Dict[str, Any]]:
        try:
            lines = [l for l in self._script_lines() if l.get("state") == state]
        except Exception as e:
            print(f"[Encouragement] Could not read the script: {e}")
            return None
        if not lines:
            return None
        # Lines written for a specific number of remaining reps win when they match
        counted = [l for l in lines if l.get("remaining") == remaining]
        if counted:
            return counted[0]
        lines = [l for l in lines if l.get("remaining") is None] or lines
        # Rotate through the state's lines so the same one isn't heard every set
        turn = self._line_turn.get(state, 0)
        self._line_turn[state] = turn + 1
        return lines[turn % len(lines)]

    def _fire(self, state: str, reason: str, now: float, **context):
        line = self._pick_line(state, context.get("remaining", 0))
        if line is None:
            return
        self._last_fired_at = now
        self.trigger_id += 1
        self.situation = state
        self.phrase_id = line["id"]
        self.message = line["text"]
        self.reason = reason
        event = {"trigger_id": self.trigger_id, "unix_ms": int(now * 1000), "state": state,
                 "phrase_id": line["id"], "text": line["text"], "reason": reason, **context}
        print(f"[Encouragement] {state}: {line['text']} ({reason})")
        if self.on_fire:
            try:
                self.on_fire(event)
            except Exception as e:
                print(f"[Encouragement] on_fire callback failed: {e}")

    def get_status(self) -> Dict[str, Any]:
        return {
            "encouragement_enabled": self.enabled,
            "encouragement_pending": False,   # lines are scripted: never waiting on a model
            "encouragement_message": self.message if self.enabled else None,
            "encouragement_situation": self.situation,
            "encouragement_phrase_id": self.phrase_id,
            "encouragement_reason": self.reason,
            "encouragement_trigger_id": self.trigger_id,
        }


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #

def _velocity_ratio(signals: Optional[Dict[str, Any]]) -> Optional[float]:
    vel = signals.get("velocity") if isinstance(signals, dict) else None
    return vel.get("ratio") if isinstance(vel, dict) else None


def _detect_slowing(durations: List[float], current_rep_elapsed: float):
    """
    Return (is_slow, note). Checks both a rep stalling right now and a
    just-completed rep that was well below the set's usual pace.
    """
    if len(durations) < _MIN_BASELINE_REPS:
        return False, ""

    baseline = statistics.median(durations)
    stall_limit = max(baseline * _STALL_RATIO, baseline + _STALL_MIN_EXTRA_SEC)
    if current_rep_elapsed > stall_limit:
        return True, f"current rep {current_rep_elapsed:.1f}s vs usual {baseline:.1f}s"

    if len(durations) >= _MIN_BASELINE_REPS + 1:
        earlier = statistics.median(durations[:-1])
        last = durations[-1]
        if last > earlier * _SLOW_RATIO:
            return True, f"last rep {last:.1f}s vs usual {earlier:.1f}s"

    return False, ""


def _is_steady(durations: List[float]) -> bool:
    if len(durations) < _STEADY_WINDOW:
        return False
    recent = durations[-_STEADY_WINDOW:]
    mean = statistics.mean(recent)
    return all(abs(d - mean) <= mean * _STEADY_TOLERANCE for d in recent)
