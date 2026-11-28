# package-detect

Fine-tune the RF-DETR Nano object detector to find packages (boxes and parcels) in images, measure how well it works, and serve it as a web app.

## Goals

1. **Fine-tuning pipeline:** a reproducible path from the raw dataset to a fine-tuned model, run with one command.
2. **Performance metrics:** how well the fine-tuned model detects packages, measured on the held-out test split with mAP, precision and recall.
3. **Serving:** a Gradio web app where anyone can upload an image and see the detected packages.

**Out of scope:** comparing against the original, not fine-tuned model. It was trained on COCO, which has no "package" class, so the comparison wouldn't mean anything.

## Latest result

5 epochs of fine-tuning from the generic RF-DETR Nano weights, scored on the test split (46 images):

| Confidence threshold | mAP@50 | mAP@50:95 | Precision | Recall |
| --- | --- | --- | --- | --- |
| 0.25 | 0.968 | 0.870 | 0.943 | 0.971 |
| 0.50 | 0.940 | 0.855 | 0.955 | 0.941 |

The threshold trades one error for another. At 0.25 the model finds more packages (higher recall) but makes more false detections; at 0.50 it is more precise but misses a few.

Full report with all charts: [20261128-171241_train.pdf](./20261128-171241_train.pdf), exported from the results viewer. Every run is also in [results/results.jsonl](./results/results.jsonl) and can be browsed in the viewer (see [Viewing results](#viewing-results)).

## Architecture

```mermaid
flowchart LR
    RF[(Roboflow<br/>Packages V4 v7)] -->|collect.py| DS[Packages-V4-7/]
    DS --> FT[finetune.py<br/>+ memory.py]
    FT -->|checkpoint| W[weight/&lt;run&gt;/]
    W --> EV[inference.py<br/>evaluate on test split]
    DS --> EV
    EV --> R[results.py]
    FT -->|epoch & memory curves| R
    R --> J[(results/results.jsonl)]
    J --> V[index.html viewer<br/>+ PDF export]
    W --> G[main.py<br/>Gradio app]
```

- **One command runs the pipeline.** [train.py](./train.py) downloads the dataset if needed, fine-tunes, evaluates the result on the test split, and records it.
- **Each step is a small module** in [src/package_detect/](./src/package_detect/): `collect`, `finetune`, `inference` (evaluation), `memory` and `results`. They follow the steps of the original notebook in [exploration/](./exploration/).
- **All results go to a single file,** `results/results.jsonl`, with one line per run. Lines are only ever added, so the file is a complete history of every run.
- **The viewer is a static page** ([index.html](./index.html) with [viewer/](./viewer/)). It reads that file and draws the charts with a local copy of Chart.js. It has no build step, works offline, and can be hosted on GitHub Pages.
- **Serving is separate.** [main.py](./main.py) loads any trained checkpoint and serves it with Gradio.

See [MAP.md](./MAP.md) for a one-line description of every file and folder.

## Methodology

1. **Data.** [Packages V4](https://universe.roboflow.com/ammar-s/packages-v4) from Roboflow Universe: version 7, COCO format, one `package` class, with fixed train, valid and test splits. The version is pinned, so every run uses exactly the same images and splits.
2. **Model.** RF-DETR Nano (30.5M parameters, 384 px input). RF-DETR is a real-time, attention-based detector that doesn't need anchor boxes. Nano is its smallest Apache 2.0 size. The original notebook used RF-DETR Base, which the rfdetr library has since deprecated. See the [model sizes](https://github.com/roboflow/rf-detr#detection).
3. **Fine-tuning.** Training starts from the pretrained weights, or from an earlier checkpoint. Epochs, batch size, gradient accumulation, learning rate and early stopping are all configurable. The defaults are the notebook's: 10 epochs, effective batch 16, learning rate 1e-4.
4. **Evaluation.** The best checkpoint is scored on the test split, which it never saw during training. It's scored at two confidence thresholds, 0.25 and 0.50, reporting mAP@50, mAP@50:95, precision and recall. Validation metrics are also recorded after every epoch, to show how training progressed.
5. **Serving.** A Gradio app draws the detected boxes and their confidence on any uploaded image.

![Gradio app](./images/gradio.png)

## Getting started

You need [uv](https://docs.astral.sh/uv/) and a Roboflow API key.

```bash
uv sync                                   # install Python 3.14 and the dependencies
echo "ROBOFLOW_KEY=<your key>" > .env     # used to download the dataset
```

## Running the pipeline

```bash
# Fine-tune from the generic RF-DETR Nano weights, using the notebook's defaults.
# The dataset downloads automatically the first time.
uv run train.py

# Fine-tune further, starting from an earlier run's checkpoint
uv run train.py --base-weight weight/<run-name>/checkpoint_best_total.pth --epochs 5

# Only score a checkpoint on the test split, no training
uv run train.py --train-false --base-weight weight/<run-name>/checkpoint_best_total.pth

# Download the dataset on its own
uv run python -m package_detect.collect

# Serve a checkpoint with Gradio (--weight is required)
uv run main.py --weight weight/<run-name>/checkpoint_best_total.pth
```

`uv run train.py --help` lists every option.

**What each run records:**
- **Weights:** the run's checkpoints are saved in `weight/<run-name>/`.
- **Result:** one line is added to `results/results.jsonl`, containing:
  - the final model's test metrics
  - the starting checkpoint's test metrics, when `--base-weight` was given
  - validation metrics and loss per epoch
  - memory use during training
  - the full configuration, including the model and dataset version

## Training on a Mac (Apple Silicon)

The default batch size (16) matches the original notebook, which ran on a Colab GPU. On a Mac the GPU shares memory with the rest of the system, so a large batch can fail with `RuntimeError: MPS backend out of memory`. In that case, use a smaller batch with gradient accumulation. The model still updates once every 16 images, so results stay comparable:

```bash
uv run train.py --batch-size 4 --grad-accum-steps 4
uv run train.py --batch-size 2 --grad-accum-steps 8   # if 4 × 4 still runs out of memory
```

Don't set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, even though the error message suggests it. It only removes the safety limit, so macOS can freeze instead of the script failing cleanly. Expect training on a Mac to be much slower than on a CUDA GPU.

### Why training logs memory use

An early training run with the larger RF-DETR Base model got slower and slower, then stalled at epoch 7. The Mac had run out of memory and was swapping heavily. Memory use per training step should stay roughly flat, so growth from one epoch to the next needed an explanation. Two causes were possible:

- **A real leak:** something keeps old tensors alive, so memory grows without limit. That's a bug to fix.
- **Allocator caching:** PyTorch keeps freed memory reserved for reuse. Multi-scale training gives every batch a different image size, so the cache can grow. That's expected behaviour, managed by the batch size.

To tell them apart, every training run now records memory every 30 seconds in `weight/<run-name>/memory.csv`, which also appears as a chart in the result. Two numbers are recorded:
- **in use:** memory held by live tensors
- **held:** everything PyTorch has reserved, cache included

If only "held" grows, it's caching. If "in use" grows too, it's a leak.

**What the data showed:** the evidence points to caching, not a leak. On the Base runs, "held" sat far above "in use" and rose between epochs, while "in use" didn't build up. On the 5-epoch Nano run above, "held" stayed flat at about 5.6 GiB for all 5 epochs, with no growth, at batch 2 × 8.

## Viewing results

```bash
uv run python -m http.server   # then open http://localhost:8000
```

[index.html](./index.html) lists every run, newest first. Click a run to see:
- its test metrics as a bar chart, each bar labelled with its value, plus a table
- validation metrics and loss per epoch
- memory use during training
- its configuration

Bad results are shown as clearly as good ones: a metric of 0 still gets a visible bar labelled "0".

**Export PDF** saves the run on screen as a PDF: choose "Save as PDF" in the print dialog. The charts are always in light colours, and the file is named after the run. [20261128-171241_train.pdf](./20261128-171241_train.pdf) was made this way.

The page can also be served as-is with GitHub Pages from the repo root. Opening `index.html` straight from disk doesn't work, because browsers block it from reading the results file.

## Resources

- [Packages V4 dataset](https://universe.roboflow.com/ammar-s/packages-v4)
- [RF-DETR](https://github.com/roboflow/rf-detr) and its [training guide](https://rfdetr.roboflow.com/develop/learn/train/)

## Notes

- The models, dataset and libraries used are subject to their own licenses.
