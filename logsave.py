"""Save per-epoch training metrics as CSV files."""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any


TRAINING_HISTORY_DIR = (
    Path(__file__).resolve().parent / "data" / "processed" / "training_history"
)


def _history_records(
    history: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(history, Mapping):
        if not history:
            raise ValueError("Training history must not be empty.")
        if any(
            isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            for values in history.values()
        ):
            raise TypeError("History dictionary values must be sequences.")

        lengths = {len(values) for values in history.values()}
        if len(lengths) != 1:
            raise ValueError("All history metric sequences must have the same length.")
        if not lengths or next(iter(lengths)) == 0:
            raise ValueError("Training history must contain at least one epoch.")

        keys = list(history)
        values_by_key = [history[key] for key in keys]
        records = [
            {key: values[index] for key, values in zip(keys, values_by_key)}
            for index in range(next(iter(lengths)))
        ]
    else:
        if isinstance(history, (str, bytes)) or not isinstance(history, Sequence):
            raise TypeError("History must be a mapping of metric sequences or a sequence of records.")
        records = [dict(record) for record in history]
        if not records:
            raise ValueError("Training history must contain at least one epoch.")

    for index, record in enumerate(records, start=1):
        if not record:
            raise ValueError(f"History record for epoch {index} must not be empty.")
        record.setdefault("epoch", index)
    return records


def save_history(
    history: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    model_name: str,
    noise_level: int | float | str | None = None,
    output_dir: str | Path = TRAINING_HISTORY_DIR,
) -> Path:
    """Save captioner or DnCNN epoch metrics to a uniquely named CSV."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    records = _history_records(history)
    safe_model_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.strip()).strip("._-")
    if not safe_model_name:
        raise ValueError("model_name must contain at least one filename-safe character.")

    sigma_label = ""
    if noise_level is not None:
        sigma_label = str(noise_level).strip().lower()
        if not sigma_label:
            raise ValueError("noise_level must not be empty.")
        sigma_label = re.sub(r"[^A-Za-z0-9._-]+", "_", sigma_label).strip("._-")
        if not sigma_label:
            raise ValueError("noise_level must contain a filename-safe character.")

    metric_fields: list[str] = []
    for record in records:
        for field in record:
            if not isinstance(field, str) or not field:
                raise ValueError("History field names must be non-empty strings.")
            if field not in {"model", "noise_level"} and field not in metric_fields:
                metric_fields.append(field)

    fieldnames = ["model", "noise_level", *metric_fields]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{safe_model_name}"
    if sigma_label:
        filename += f"_sigma{sigma_label}"
    filename += f"_{timestamp}.csv"

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename

    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for record in records:
            row = {
                "model": model_name.strip(),
                "noise_level": noise_level if noise_level is not None else "",
                **record,
            }
            writer.writerow(row)

    return destination
