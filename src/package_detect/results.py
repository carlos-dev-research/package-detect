"""Append script results to results/results.jsonl, the single source of truth.

Every line of results/results.jsonl is one complete result: a JSON object with
its name, metadata, metrics and chart series (format in CLAUDE.md). The viewer
(index.html) loads this one file, lists the results by name, and draws the
charts for the one you click.

Usage from a script:

    from package_detect.results import Result

    result = Result(__file__, title="Fine-tuned model (test split)",
                    config={"weight": "weight/checkpoint_best_total.pth"})
    result.metrics("threshold 0.25", {"map50": 0.97, "precision": 0.87, "recall": 0.99})
    result.metrics("threshold 0.50", {"map50": 0.94, "precision": 0.97, "recall": 0.94})
    for epoch, loss in enumerate(losses, 1):
        result.point("Training loss", x=epoch, values={"train": loss}, x_label="epoch")
    result.save()

Nothing is written until save(), which appends one line. Existing lines are
never changed.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

RESULTS_FILE = Path(__file__).resolve().parents[2] / "results" / "results.jsonl"
STAMP_FORMAT = "%Y%m%d-%H%M%S"


class Result:
    """One result, built up in memory and appended to results.jsonl by save()."""

    def __init__(
        self,
        script: str | Path,
        title: str | None = None,
        description: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.script = Path(script).stem
        self.created_at = datetime.now()
        self.name = f"{self.created_at.strftime(STAMP_FORMAT)}_{self.script}"
        self.title = title
        self.description = description
        self.config = config
        self._metrics: dict[str, dict[str, float]] = {}
        self._series: dict[str, dict[str, Any]] = {}

    def metric(self, group: str, name: str, value: float) -> None:
        """One metric value for a group (a model, a threshold, …)."""
        self._metrics.setdefault(group, {})[name] = value

    def metrics(self, group: str, values: dict[str, float]) -> None:
        """Several metric values for the same group."""
        for name, value in values.items():
            self.metric(group, name, value)

    def point(
        self,
        chart: str,
        x: float | str,
        values: dict[str, float],
        x_label: str | None = None,
        y_label: str | None = None,
    ) -> None:
        """One x position on a line chart, with a y value for each line.

        Lines missing at some x get null there (a gap in the chart).
        """
        series = self._series.setdefault(chart, {"title": chart, "x": [], "lines": {}})
        if x_label is not None:
            series.setdefault("x_label", x_label)
        if y_label is not None:
            series.setdefault("y_label", y_label)

        if x in series["x"]:
            at = series["x"].index(x)
        else:
            series["x"].append(x)
            at = len(series["x"]) - 1
            for line_values in series["lines"].values():
                line_values.append(None)

        for line, value in values.items():
            line_values = series["lines"].setdefault(line, [None] * len(series["x"]))
            line_values[at] = value

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "name": self.name,
            "script": self.script,
            "created_at": self.created_at.isoformat(timespec="seconds"),
        }
        for key in ("title", "description", "config"):
            if getattr(self, key) is not None:
                record[key] = getattr(self, key)
        if self._metrics:
            record["metrics"] = self._metrics
        if self._series:
            record["series"] = list(self._series.values())
        return record

    def save(self, results_file: Path = RESULTS_FILE) -> Path:
        """Append this result to results.jsonl as one line."""
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with results_file.open("a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")
        return results_file
