"""Download the Packages V4 dataset (version 7, COCO format) from Roboflow Universe.

Needs ROBOFLOW_KEY in .env at the repo root. Run on its own with:

    uv run python -m package_detect.collect
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Pinned: every result must come from the same dataset version, whose
# train/valid/test split is fixed by the publisher. Don't change it.
WORKSPACE = "ammar-s"
PROJECT = "packages-v4"
VERSION = 7
DATASET_ID = f"{WORKSPACE}/{PROJECT}/{VERSION}"
DATASET_DIR = REPO_ROOT / f"Packages-V4-{VERSION}"
SPLITS = ("train", "valid", "test")


def download_dataset(dataset_dir: Path = DATASET_DIR) -> Path:
    """Download the dataset into dataset_dir and return its path."""
    from roboflow import Roboflow

    load_dotenv(REPO_ROOT / ".env")
    key = os.getenv("ROBOFLOW_KEY")
    if not key:
        raise RuntimeError("ROBOFLOW_KEY is not set; add it to .env at the repo root")

    project = Roboflow(api_key=key).workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("coco", location=str(dataset_dir))
    return Path(dataset.location)


def is_downloaded(dataset_dir: Path = DATASET_DIR) -> bool:
    """True when every split has its COCO annotation file."""
    return all((dataset_dir / split / "_annotations.coco.json").exists() for split in SPLITS)


def ensure_dataset(dataset_dir: Path = DATASET_DIR) -> Path:
    """Return dataset_dir, downloading the dataset first if it isn't there."""
    if is_downloaded(dataset_dir):
        return dataset_dir
    print(f"Dataset not found in {dataset_dir}, downloading…")
    return download_dataset(dataset_dir)


if __name__ == "__main__":
    print(f"Dataset ready in {download_dataset()}")
