"""Log accelerator memory during training, to tell caching growth from a real leak.

MemoryMonitor runs a background thread that appends a row to
<output_dir>/memory.csv every `interval` seconds:

    elapsed_min     minutes since training started
    epochs_logged   epochs with validation metrics in rfdetr's metrics.csv so far
    allocated_gib   memory held by live tensors (what training actually uses)
    held_gib        memory PyTorch holds from the system, including its cache

How to read it: if only held_gib grows across epochs, the allocator is
caching freed buffers (not a leak). If allocated_gib grows too, something is
keeping tensors alive. A step up each time epochs_logged increases points at
the validation pass.

Each row is flushed as it's written, so the file is useful even if the run is
killed. Works on MPS (Apple Silicon) and CUDA; on CPU-only machines the memory
columns are empty.
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import torch

GIB = 1024**3
COLUMNS = ["elapsed_min", "epochs_logged", "allocated_gib", "held_gib"]


def memory_gib() -> tuple[float | None, float | None]:
    """(memory used by live tensors, memory held from the system) in GiB."""
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / GIB, torch.mps.driver_allocated_memory() / GIB
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / GIB, torch.cuda.memory_reserved() / GIB
    return None, None


def epochs_logged(metrics_csv: Path) -> int:
    """Number of epochs that have validation metrics in rfdetr's metrics.csv."""
    if not metrics_csv.exists():
        return 0
    with metrics_csv.open(newline="") as f:
        return len({row["epoch"] for row in csv.DictReader(f) if row.get("val/mAP_50")})


class MemoryMonitor:
    """Context manager: samples memory in a daemon thread while the block runs."""

    def __init__(self, output_dir: Path, interval: float = 30.0) -> None:
        self.path = output_dir / "memory.csv"
        self.metrics_csv = output_dir / "metrics.csv"
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="memory-monitor", daemon=True)
        self._start = 0.0

    def __enter__(self) -> MemoryMonitor:
        self._start = time.monotonic()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _sample(self) -> list[object]:
        allocated, held = memory_gib()
        try:
            epochs = epochs_logged(self.metrics_csv)
        except (OSError, csv.Error, KeyError):
            epochs = ""  # metrics.csv mid-write; skip this reading
        return [
            round((time.monotonic() - self._start) / 60, 2),
            epochs,
            "" if allocated is None else round(allocated, 3),
            "" if held is None else round(held, 3),
        ]

    def _run(self) -> None:
        try:
            with self.path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(COLUMNS)
                while True:
                    writer.writerow(self._sample())
                    f.flush()
                    if self._stop.wait(self.interval):
                        writer.writerow(self._sample())  # one last reading at the end
                        f.flush()
                        return
        except Exception as error:  # never let monitoring break training
            print(f"memory monitor stopped: {error}")


def memory_curve(output_dir: Path) -> dict[float, dict[str, float]]:
    """memory.csv as chart points: {elapsed_min: {"in use": GiB, "held": GiB}}."""
    path = output_dir / "memory.csv"
    if not path.exists():
        return {}
    points: dict[float, dict[str, float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            values = {}
            if row.get("allocated_gib"):
                values["in use"] = float(row["allocated_gib"])
            if row.get("held_gib"):
                values["held"] = float(row["held_gib"])
            if values:
                points[float(row["elapsed_min"])] = values
    return points
