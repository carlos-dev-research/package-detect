"""Fine-tune RF-DETR Nano on Packages V4 and record how well it performs.

Each run appends one result to results/results.jsonl:

- With --base-weight, that weight is scored on the test split first
  ("initial @0.25" / "initial @0.50").
- The model is fine-tuned from --base-weight (or the generic pretrained
  weights) into --output-weight, and the best checkpoint is scored on the
  test split ("final @0.25" / "final @0.50"), with per-epoch validation
  curves.
- With --train-false, training is skipped and only --base-weight is scored
  ("@0.25" / "@0.50").

Examples:

    uv run train.py
    uv run train.py --epochs 20 --lr 5e-5
    uv run train.py --base-weight weight/20261128-143005_train/checkpoint_best_total.pth --epochs 5
    uv run train.py --train-false --base-weight weight/20261128-143005_train/checkpoint_best_total.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

from package_detect.collect import DATASET_DIR, DATASET_ID, REPO_ROOT, ensure_dataset
from package_detect.finetune import epoch_curves, finetune
from package_detect.inference import MODEL_NAME, evaluate, load_model
from package_detect.memory import memory_curve
from package_detect.results import Result

WEIGHT_DIR = REPO_ROOT / "weight"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune RF-DETR Nano on Packages V4 and record test metrics in results/results.jsonl.",
    )
    parser.add_argument(
        "--base-weight", type=Path, default=None,
        help="RF-DETR Nano checkpoint to start from (and to score as 'initial'); default: generic RF-DETR Nano weights",
    )
    parser.add_argument(
        "--output-weight", type=Path, default=None,
        help="folder for this run's checkpoints and logs; default: weight/<run-name>/",
    )
    parser.add_argument(
        "--train-false", action="store_true",
        help="skip training and only score --base-weight on the test split",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--early-stopping", action=argparse.BooleanOptionalAction, default=True,
        help="stop when validation mAP stops improving (default: on)",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)

    args = parser.parse_args()
    if args.train_false and args.base_weight is None:
        parser.error("--train-false needs --base-weight: the generic weights have no package class to score")
    if args.base_weight is not None and not args.base_weight.is_file():
        parser.error(f"--base-weight {args.base_weight} does not exist")
    return args


def display(path: Path | None) -> str | None:
    """Path relative to the repo when it's inside it, for portable result configs."""
    if path is None:
        return None
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def add_scores(result: Result, prefix: str, scores: dict[float, dict[str, float]]) -> None:
    for threshold, metrics in scores.items():
        result.metrics(f"{prefix}@{threshold:.2f}", metrics)


def main() -> None:
    args = parse_args()
    start = display(args.base_weight) or "generic RF-DETR Nano weights"

    if args.train_false:
        result = Result(
            __file__,
            title=f"Evaluation of {start}",
            description="Test split, no training.",
            config={"model": MODEL_NAME, "base_weight": start, "train": False, "dataset": DATASET_ID, "dataset_dir": display(args.dataset_dir)},
        )
    else:
        result = Result(
            __file__,
            title=f"Fine-tuning, {args.epochs} epochs from {start}",
            description="Test split metrics before (if starting from a package checkpoint) and after fine-tuning, "
                        "plus validation curves per epoch.",
        )
        output_dir = args.output_weight or WEIGHT_DIR / result.name
        result.config = {
            "model": MODEL_NAME,
            "base_weight": start,
            "output_weight": display(output_dir),
            "train": True,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "lr": args.lr,
            "early_stopping": args.early_stopping,
            "dataset": DATASET_ID,
            "dataset_dir": display(args.dataset_dir),
        }

    dataset_dir = ensure_dataset(args.dataset_dir)

    if args.base_weight is not None:
        print(f"Scoring {start} on the test split…")
        scores = evaluate(load_model(args.base_weight), dataset_dir)
        add_scores(result, "" if args.train_false else "initial ", scores)

    if not args.train_false:
        print(f"Fine-tuning from {start} into {display(output_dir)}…")
        checkpoint = finetune(
            dataset_dir,
            output_dir,
            base_weight=args.base_weight,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            early_stopping=args.early_stopping,
        )
        result.config["output_weight"] = display(checkpoint)

        for chart, points in epoch_curves(output_dir).items():
            for epoch, values in points.items():
                result.point(chart, epoch, values, x_label="epoch")
        for minute, values in memory_curve(output_dir).items():
            result.point("Accelerator memory during training", minute, values, x_label="minutes", y_label="GiB")

        print(f"Scoring {display(checkpoint)} on the test split…")
        add_scores(result, "final ", evaluate(load_model(checkpoint), dataset_dir))

    result.save()
    print(f"Saved result {result.name} to results/results.jsonl")


if __name__ == "__main__":
    main()
