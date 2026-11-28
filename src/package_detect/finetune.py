"""Fine-tune RF-DETR Nano on the dataset and read its per-epoch curves.

Follows the training cell in exploration/first-exploration.ipynb, with
RFDETRNano in place of the notebook's RFDETRBase (see MODEL in inference.py). rfdetr
writes everything for a run (checkpoints, metrics.csv, plots) into
output_dir; the best weights end up in checkpoint_best_total.pth. Memory use
during training is logged to output_dir/memory.csv (see memory.py).
"""

from __future__ import annotations

import csv
from pathlib import Path

from package_detect.inference import MODEL, load_checkpoint
from package_detect.memory import MemoryMonitor

BEST_CHECKPOINT = "checkpoint_best_total.pth"

# metrics.csv column -> line name, per chart.
EPOCH_CHARTS: dict[str, dict[str, str]] = {
    "Validation metrics per epoch": {
        "val/mAP_50": "mAP@50",
        "val/mAP_50_95": "mAP@50:95",
        "val/precision": "precision",
        "val/recall": "recall",
    },
    "Loss per epoch": {
        "train/loss": "train",
        "val/loss": "valid",
    },
}


def finetune(
    dataset_dir: Path,
    output_dir: Path,
    base_weight: Path | None = None,
    epochs: int = 10,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    lr: float = 1e-4,
    early_stopping: bool = True,
) -> Path:
    """Train from base_weight (generic pretrained weights when None) and return the best checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint(base_weight) if base_weight else MODEL()
    with MemoryMonitor(output_dir):  # writes output_dir/memory.csv every 30 s
        model.train(
            dataset_dir=str(dataset_dir),
            output_dir=str(output_dir),
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            early_stopping=early_stopping,
            progress_bar="tqdm",  # rfdetr 1.12 defaults to no progress bar
        )

    checkpoint = output_dir / BEST_CHECKPOINT
    if not checkpoint.exists():
        raise FileNotFoundError(f"training finished but {checkpoint} was not written")
    return checkpoint


def epoch_curves(output_dir: Path) -> dict[str, dict[int, dict[str, float]]]:
    """Per-epoch values from rfdetr's metrics.csv: {chart: {epoch: {line: value}}}.

    Epochs are numbered from 1. metrics.csv has one row per logging step, so
    the last value logged in an epoch is used. A column logged both per step
    and per epoch appears with an "_epoch" suffix, which is preferred.
    """
    path = output_dir / "metrics.csv"
    if not path.exists():
        return {}

    last: dict[int, dict[str, float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("epoch"):
                continue
            epoch = int(float(row["epoch"])) + 1
            for column, value in row.items():
                if column == "epoch" or value in ("", None):
                    continue
                try:
                    last.setdefault(epoch, {})[column] = float(value)
                except ValueError:
                    continue

    curves: dict[str, dict[int, dict[str, float]]] = {}
    for chart, columns in EPOCH_CHARTS.items():
        for epoch, values in sorted(last.items()):
            points = {}
            for column, line in columns.items():
                value = values.get(f"{column}_epoch", values.get(column))
                if value is not None:
                    points[line] = value
            if points:
                curves.setdefault(chart, {})[epoch] = points
    return curves
