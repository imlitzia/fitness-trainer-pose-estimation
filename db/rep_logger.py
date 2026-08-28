"""
Per-repetition CSV logger for live workouts.

When a workout is started from the web UI, one of these is opened and a row is
appended for every counted rep, capturing:
- rep number (overall + per set)
- completion time (rep duration) and elapsed time since the workout started
- rep velocity (deg/sec)
- range of motion (deg)
- which side / hand was used (left / right / both)
- the joint angles measured at rep completion

The output directory is chosen by the user; the file name is
``<exercise>_<timestamp>.csv``.
"""

import csv
import os
import time
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional


class RepCSVLogger:
    """Streams one CSV row per completed repetition to a user-chosen folder."""

    def __init__(
        self,
        output_dir: str,
        exercise_type: str,
        angle_keys: Iterable[str],
        sets_goal: int = 0,
        rep_goal: int = 0,
    ):
        raw_dir = (output_dir or "").strip()
        self.output_dir = os.path.abspath(os.path.expanduser(raw_dir))
        os.makedirs(self.output_dir, exist_ok=True)

        self.exercise_type = exercise_type
        self.angle_keys: List[str] = list(angle_keys)
        self.sets_goal = sets_goal
        self.rep_goal = rep_goal

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(self.output_dir, f"{exercise_type}_{stamp}.csv")

        self._start_time = time.time()
        self._rows_written = 0

        self._fieldnames: List[str] = [
            "rep_number",
            "set_number",
            "rep_in_set",
            "timestamp",
            "elapsed_time_sec",
            "completion_time_sec",
            "rep_velocity_deg_per_sec",
            "range_of_motion_deg",
            "side",
            "inter_rep_pause_sec",
            "shakiness",
            "form_score",
        ] + [f"angle_{key}" for key in self.angle_keys]

        # Opened for the whole workout; flushed after every rep so the file is
        # usable even if the process is killed mid-set.
        self._file = open(self.filepath, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
        self._writer.writeheader()
        self._file.flush()

    def log_rep(
        self,
        *,
        set_number: int,
        rep_in_set: int,
        metrics: Dict[str, Any],
        angles: Optional[Dict[str, Any]] = None,
        form_score: Any = None,
    ) -> None:
        """Append a single rep. ``metrics`` is the engine's rep_completed dict."""
        angles = angles or {}
        now = time.time()
        self._rows_written += 1

        row: Dict[str, Any] = {
            "rep_number": self._rows_written,
            "set_number": set_number,
            "rep_in_set": rep_in_set,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "elapsed_time_sec": round(now - self._start_time, 2),
            "completion_time_sec": round(float(metrics.get("duration", 0.0)), 3),
            "rep_velocity_deg_per_sec": round(float(metrics.get("velocity", 0.0)), 2),
            "range_of_motion_deg": round(float(metrics.get("rom", 0.0)), 2),
            "side": metrics.get("side", "n/a"),
            "inter_rep_pause_sec": round(float(metrics.get("inter_rep_pause", 0.0)), 3),
            "shakiness": round(float(metrics.get("shakiness", 0.0)), 3),
            "form_score": "" if form_score is None else form_score,
        }

        for key in self.angle_keys:
            value = angles.get(key)
            row[f"angle_{key}"] = round(float(value), 2) if isinstance(value, (int, float)) else ""

        self._writer.writerow(row)
        self._file.flush()

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def close(self) -> None:
        try:
            self._file.close()
        except Exception:
            pass
