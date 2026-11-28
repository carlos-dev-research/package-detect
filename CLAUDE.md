# CLAUDE.md

Guidance for working in this repo. [README.md](README.md) is the human-facing overview; [MAP.md](MAP.md) describes every file and folder in one line.

## Project goals

This project fine-tunes RF-DETR Nano (`RFDETRNano`) to detect packages (boxes and parcels) in images. It has three goals:

1. **Show a fine-tuning pipeline:** collect the dataset, fine-tune, evaluate and serve, each step as a script, run end to end by `uv run train.py`.
2. **Measure how well the fine-tuned model performs** on the test split. The metrics are mAP@50, mAP@50:95, precision and recall, at confidence thresholds 0.25 and 0.50. Results go to `results/results.jsonl` and are viewed in [index.html](index.html).
3. **Serve the fine-tuned model** with the Gradio app in [main.py](main.py), using the checkpoint passed with `--weight`.

**Out of scope:** comparing against the base (COCO-pretrained, not fine-tuned) model. COCO has no package class, so the comparison isn't meaningful. The generic weights are never scored.

## Fixed decisions (don't change without asking)

- **Model: RF-DETR Nano.**
  - It's set once, as `MODEL = RFDETRNano` in [src/package_detect/inference.py](src/package_detect/inference.py). Training, evaluation and serving all use it.
  - Every result records `"model": "RFDETRNano"` in its config.
  - The notebook in `exploration/` used `RFDETRBase`, which rfdetr has deprecated. Base results and checkpoints aren't comparable with Nano ones, and the loader refuses any checkpoint whose `model_name` isn't `MODEL_NAME`.
- **Dataset: Packages V4, version 7 only.**
  - It's pinned as `VERSION` in [src/package_detect/collect.py](src/package_detect/collect.py). Downloading it needs `ROBOFLOW_KEY` in `.env`.
  - The train/valid/test split comes fixed with the Roboflow version. Never re-split, move images between splits, or add images.
  - Every result records `"dataset": "ammar-s/packages-v4/7"`.
- **Python 3.14** (set in `.python-version` and `requires-python`).
  - On 3.14, rfdetr skips TorchScript, which torch 2.15 deprecates. Older Pythons print `torch.jit.script` warnings on every run.
  - opencv isn't a direct dependency; `main.py` draws with Pillow. Keep it that way, because `opencv-python` had no 3.14 wheel for macOS.
- **Dependencies are managed with `uv`.** Add packages with `uv add <pkg>`, and run code with `uv run …`. Never use `pip install`, and never install packages from inside scripts.
- **Scripts only.** Every pipeline step is a script that can be run on its own. The notebook in `exploration/first-exploration.ipynb` is reference only, so no new work goes there.
- **Imports:** the package is installed in editable mode by `uv sync`. Import with `from package_detect.<module> import …`. Never use `src.` prefixes or `sys.path` changes, and keep `__init__.py` empty apart from its docstring.

## Architecture

```
collect.py ──► Packages-V4-7/ ──► finetune.py (+ memory.py) ──► weight/<run>/checkpoint_best_total.pth
                                       │                                   │
                                       ▼                                   ▼
                     epoch curves, memory curve          inference.py: evaluate on the test split
                                       └──────────────► results.py ◄───────┘
                                                            │
                                                            ▼
                                                 results/results.jsonl ──► index.html viewer (+ PDF export)
weight/<run>/checkpoint_best_total.pth ──► main.py (Gradio)
```

[train.py](train.py) is the orchestrator and the only script that writes results. The notebook in `exploration/` is the reference for each step, and the modules follow it closely.

## Pipeline code

- **[collect.py](src/package_detect/collect.py):** `download_dataset()` and `ensure_dataset()` put the dataset into `Packages-V4-7/` (git-ignored). The module also runs on its own: `uv run python -m package_detect.collect`.
- **[inference.py](src/package_detect/inference.py):**
  - `load_model(weight)` returns an inference predictor for `MODEL`.
  - `evaluate(model, dataset_dir)` scores the test split at thresholds 0.25 and 0.50, with NMS 0.5. It returns `{threshold: {map50, map50_95, precision, recall}}`.
  - Each image is predicted once at the lowest threshold; the higher threshold keeps only the boxes at or above it.
  - **Class-ID mapping (never remove):** Roboflow's export has a placeholder `packages` category at id 0, so the labels say `package` = 1. rfdetr trains without the placeholder, so the model predicts `package` = 0. `class_id_mapping` matches the two by class name before scoring.
  - Before that mapping, boxes whose class ID is beyond the model's classes are dropped. The detection head has one spare output slot (class 1 here), and an undertrained model puts low-confidence junk there.
  - mAP is computed *after* the confidence threshold, as the notebook did. So a barely trained model whose confidence sits below 0.25 scores 0 on the test split, while validation mAP (computed on all boxes) is high. That's expected, not a bug.
- **rfdetr 1.12 API notes:**
  - Load fine-tuned checkpoints with `load_checkpoint(path)`. It reads the class count from the detection head and passes it as `num_classes`; without it, `MODEL(pretrain_weights=…)` assumes 90 COCO classes and warns.
  - Don't use `from_checkpoint()`. It scans every model class rfdetr ships, which fires deprecation warnings for classes this project doesn't use.
  - Get a predictor with `.inference(compile=False)` and call `predict()` on it. `optimize_for_inference()`, used by the notebook, was removed in rfdetr 1.11.
- **[finetune.py](src/package_detect/finetune.py):**
  - `finetune(...)` trains from a base weight into an output folder and returns `checkpoint_best_total.pth`. It sets `progress_bar="tqdm"`, because rfdetr 1.12 shows no progress bar by default.
  - `epoch_curves()` turns rfdetr's `metrics.csv` into per-epoch validation and loss curves. rfdetr logs no validation loss here, so the loss chart only has a "train" line.
- **[memory.py](src/package_detect/memory.py):**
  - `MemoryMonitor` wraps training. It's a background thread that writes `memory.csv` to the run folder every 30 seconds: elapsed minutes, epochs logged, memory in use by tensors, and memory held by PyTorch, cache included.
  - **Why it exists:** a Base run on a Mac stalled in swap at epoch 7. The monitor tells allocator caching (only "held" grows) apart from a real leak ("in use" grows too).
  - **Findings so far:** it's caching, not a leak. The 5-epoch Nano run stayed flat at about 5.6 GiB held.
  - Keep the monitor running on every training run.
- **[train.py](train.py):** the CLI.
  - Key options: `--base-weight`, `--output-weight` (default `weight/<run-name>/`) and `--train-false`, plus `--epochs`, `--batch-size`, `--grad-accum-steps`, `--lr`, `--[no-]early-stopping` and `--dataset-dir`.
  - **Training runs** produce metric groups `final @0.25` and `final @0.50`. When `--base-weight` is given, they also produce `initial @0.25` and `initial @0.50`. Each result also includes the epoch curves and a "memory during training" chart.
  - **With `--train-false`,** `--base-weight` is required, and the result has `@0.25` and `@0.50`.
- **[main.py](main.py):** the Gradio app. `--weight` is required and has no default, and the file must exist.
- **Training on a Mac:**
  - If the default `--batch-size 16 --grad-accum-steps 1` runs out of MPS memory, use `4` × `4`, or `2` × `8`.
  - Keep `batch_size × grad_accum_steps = 16`, so results stay comparable across machines.
  - Don't change the defaults to suit the Mac, and never suggest `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`.

## Folder conventions

- **`weight/`:** checkpoints, one folder per run (`weight/<run-name>/`). The folder is committed via `weight/.gitkeep`, but its contents are git-ignored.
- **`results/results.jsonl`:** the single source of truth for every run's output.
  - Each line is one result, named `<YYYYMMDD-HHMMSS>_<script-name>`.
  - Lines are only ever appended, never edited.
  - The file is committed. Never add `results/` to `.gitignore`.
- **Exported PDFs:** reports exported from the viewer (for example `20261128-171241_train.pdf` at the repo root) are named after their result. The README links to the latest one.

## Results and the viewer

Scripts record results only through the `Result` class in [src/package_detect/results.py](src/package_detect/results.py):

```python
from package_detect.results import Result

result = Result(__file__, title="Fine-tuned model, test split", config={"model": "RFDETRNano"})
result.metrics("final @0.25", {"map50": 0.97, "precision": 0.94, "recall": 0.97})
result.metrics("final @0.50", {"map50": 0.94, "precision": 0.96, "recall": 0.94})
result.point("Loss per epoch", x=epoch, values={"train": 4.7}, x_label="epoch")
result.save()  # appends one line to results/results.jsonl
```

[index.html](index.html) is a static viewer for this file, with its HTML, CSS and JS in [viewer/](viewer/).
- **Offline:** Chart.js 4.4.7 is vendored at [viewer/vendor/chart.umd.min.js](viewer/vendor/chart.umd.min.js), so nothing is loaded from the network.
- **Display:** it lists results newest first, and each result has its own link, `index.html#<name>`. Every bar is labelled with its value, and a 0 still shows as a stub, so bad results are visible.
- **Export PDF:** the button prints the result on screen through the browser's print dialog. While exporting, the charts are redrawn in light colours at 2× resolution and swapped for images, and print CSS hides the sidebar. Don't add a PDF library for this.
- **Serving:** there's no build step, so GitHub Pages can serve it from the repo root. Locally, run `uv run python -m http.server`. Opening the file directly from disk doesn't work, because browsers block `fetch` on `file://`.

### Result format

Each line of `results/results.jsonl` is one JSON object (shown here over several lines):

```json
{
  "name": "20261128-171241_train",
  "script": "train",
  "created_at": "2026-11-28T17:12:41",
  "title": "Fine-tuning, 5 epochs from generic RF-DETR Nano weights",
  "description": "One or two sentences on what this run shows.",
  "config": { "model": "RFDETRNano", "epochs": 5, "lr": 0.0001, "dataset": "ammar-s/packages-v4/7" },
  "metrics": {
    "final @0.25": { "map50": 0.968, "map50_95": 0.870, "precision": 0.943, "recall": 0.971 },
    "final @0.50": { "map50": 0.940, "map50_95": 0.855, "precision": 0.955, "recall": 0.941 }
  },
  "series": [
    { "title": "Loss per epoch", "x_label": "epoch", "x": [1, 2, 3], "lines": { "train": [5.4, 4.6, 4.0] } }
  ]
}
```

- `name`, `script` and `created_at` are always present. Everything else is optional.
- **`metrics`** becomes a grouped bar chart plus a table, with one colour per group.
- **`series`** is a list. Each entry becomes a line chart, and each key in `lines` is one line, aligned with `x`. A `null` shows as a gap.
- **`config`** is shown as a key/value table.
- A result with neither `metrics` nor `series` is shown as raw JSON. Lines that aren't valid JSON, or have no `name`, are skipped and reported.

Keep this format stable. If a new kind of chart is needed, add a new optional field with a renderer in `viewer/app.js`, rather than changing the meaning of an existing field.
