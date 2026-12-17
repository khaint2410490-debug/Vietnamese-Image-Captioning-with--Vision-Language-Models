"""Wall-clock timers for model training runs."""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import torch

from project_paths import PROCESSED_DATA_DIR


TRAINING_TIMES_PATH = PROCESSED_DATA_DIR / "training_times.csv"
FIELDNAMES = [
    "run_tag",
    "phase",
    "started_at",
    "ended_at",
    "duration_seconds",
    "duration_hms",
    "status",
    "error_type",
]


class TrainingTimer:
    def __init__(
        self,
        run_tag: str,
        phase: str,
        *,
        device: torch.device | str | None = None,
        output_path: str | Path = TRAINING_TIMES_PATH,
    ) -> None:
        if not isinstance(run_tag, str) or not run_tag.strip():
            raise ValueError("run_tag must not be empty.")
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError("phase must not be empty.")

        self.run_tag = run_tag
        self.phase = phase
        self.device = torch.device(device) if device is not None else None
        self.output_path = Path(output_path)
        self.started_at: datetime | None = None
        self._start_time: float | None = None

    def _synchronize_device(self) -> None:
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def __enter__(self) -> TrainingTimer:
        self._synchronize_device()
        self.started_at = datetime.now().astimezone()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self.started_at is None or self._start_time is None:
            raise RuntimeError("TrainingTimer was not started.")

        self._synchronize_device()
        ended_at = datetime.now().astimezone()
        duration_seconds = time.perf_counter() - self._start_time
        total_seconds = int(duration_seconds)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        duration_hms = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        status = "failed" if exc_type is not None else "completed"

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_path.exists() or self.output_path.stat().st_size == 0
        with self.output_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "run_tag": self.run_tag,
                    "phase": self.phase,
                    "started_at": self.started_at.isoformat(timespec="seconds"),
                    "ended_at": ended_at.isoformat(timespec="seconds"),
                    "duration_seconds": f"{duration_seconds:.3f}",
                    "duration_hms": duration_hms,
                    "status": status,
                    "error_type": exc_type.__name__ if exc_type is not None else "",
                }
            )

        print(
            f"[Timer] {self.run_tag} / {self.phase}: "
            f"{duration_hms} ({duration_seconds:.3f} sec, {status})"
        )
        return False
