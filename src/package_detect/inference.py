"""Run an RF-DETR model over a dataset split and score its detections.

Follows the evaluation in exploration/first-exploration.ipynb: predict on every
image of the split, apply NMS at 0.5, and compute mAP, precision and recall
with supervision at each confidence threshold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv
import torch
from PIL import Image
from rfdetr import RFDETRInference, RFDETRNano
from supervision.metrics import MeanAveragePrecision, Precision, Recall
from tqdm import tqdm

THRESHOLDS = (0.25, 0.50)
NMS_THRESHOLD = 0.5

# The model size used across the pipeline (train, evaluate, serve). The
# notebook in exploration/ used RFDETRBase, which rfdetr has since deprecated.
MODEL = RFDETRNano
MODEL_NAME = MODEL.__name__  # "RFDETRNano", recorded in every result's config


def checkpoint_num_classes(path: Path) -> int:
    """Number of classes a fine-tuned checkpoint was trained on.

    Read from the detection head's shape (one extra row is the background
    class). mmap keeps this cheap: only that tensor is read from disk.

    Also checks that the checkpoint was trained with MODEL: a checkpoint from
    another size (such as the RFDETRBase runs made before the switch to Nano)
    has a different architecture and can't be loaded into it.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    trained_with = checkpoint.get("model_name")
    if trained_with and trained_with != MODEL_NAME:
        raise ValueError(
            f"{path} was trained with {trained_with}, but this pipeline uses {MODEL_NAME}. "
            f"Train a new checkpoint with `uv run train.py`."
        )
    return int(checkpoint["model"]["class_embed.weight"].shape[0]) - 1


def load_checkpoint(path: Path) -> RFDETRNano:
    """MODEL (RF-DETR Nano) with the weights and class count of a fine-tuned checkpoint.

    MODEL(pretrain_weights=...) alone assumes COCO's 90 classes and warns,
    so the class count is passed explicitly. (rfdetr's from_checkpoint() reads
    it too, but it scans every model class rfdetr ships, which fires
    deprecation warnings for classes this project never uses.)
    """
    return MODEL(pretrain_weights=str(path), num_classes=checkpoint_num_classes(path))


def load_model(weight: Path | None = None) -> RFDETRInference:
    """Inference predictor for MODEL from `weight`, or its generic pretrained weights when None.

    The notebook called optimize_for_inference(compile=False). rfdetr 1.11 removed
    that in favour of inference(), which returns a separate predictor object, so
    the full model is released once this returns.
    """
    model = load_checkpoint(weight) if weight else MODEL()
    return model.inference(compile=False)


def evaluate(
    model: RFDETRInference,
    dataset_dir: Path,
    split: str = "test",
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[float, dict[str, float]]:
    """Score the model on one split, once per confidence threshold.

    Returns {threshold: {"map50", "map50_95", "precision", "recall"}}.
    Each image is predicted once at the lowest threshold; the higher
    thresholds keep only the boxes at or above them. That gives the same
    detections as predicting again at each threshold, in one pass.
    """
    split_dir = Path(dataset_dir) / split
    dataset = sv.DetectionDataset.from_coco(
        images_directory_path=str(split_dir),
        annotations_path=str(split_dir / "_annotations.coco.json"),
        mask_rasterizer="supervision",  # boxes only; pinned so a supervision default change can't alter loading
    )
    to_dataset_id = class_id_mapping(model.class_names, dataset.classes)

    lowest = min(thresholds)
    targets: list[sv.Detections] = []
    predictions: dict[float, list[sv.Detections]] = {t: [] for t in thresholds}

    for path, _image, annotations in tqdm(dataset, desc=f"Evaluating {split}"):
        with Image.open(path) as image:
            detections = model.predict(image.convert("RGB"), threshold=lowest)
        # The detection head has one more output than there are classes; boxes
        # on that spare slot aren't a real class (a barely trained model puts
        # low-confidence junk there), so drop them before mapping.
        detections = detections[detections.class_id < len(to_dataset_id)]
        detections.class_id = to_dataset_id[detections.class_id]
        detections = detections.with_nms(threshold=NMS_THRESHOLD)
        targets.append(annotations)
        for t in thresholds:
            predictions[t].append(detections[detections.confidence >= t])

    return {t: score(predictions[t], targets) for t in thresholds}


def class_id_mapping(model_classes: list[str], dataset_classes: list[str]) -> np.ndarray:
    """Array mapping the model's class ids to the dataset's, matched by class name.

    The two numberings differ: Roboflow's COCO export starts with a placeholder
    category ("packages", id 0) before the real "package" (id 1). supervision
    keeps both, so labels say package = 1. rfdetr drops the placeholder when
    training, so the model predicts package = 0. Without this mapping every
    prediction would be scored as the wrong class.
    """
    missing = [name for name in model_classes if name not in dataset_classes]
    if missing:
        raise ValueError(f"model classes {missing} are not in the dataset classes {dataset_classes}")
    return np.array([dataset_classes.index(name) for name in model_classes], dtype=int)


def score(predictions: list[sv.Detections], targets: list[sv.Detections]) -> dict[str, float]:
    """mAP@50, mAP@50:95, and precision and recall at IoU 0.5."""
    map_result = MeanAveragePrecision().update(predictions, targets).compute()
    precision = Precision().update(predictions, targets).compute()
    recall = Recall().update(predictions, targets).compute()
    return {
        "map50": float(map_result.map50),
        "map50_95": float(map_result.map50_95),
        "precision": float(precision.precision_at_50),
        "recall": float(recall.recall_at_50),
    }
