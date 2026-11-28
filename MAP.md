# MAP

One line per file and folder.

## Root

- [README.md](README.md): the project overview, covering goals, latest result, architecture, how to run it, and why training logs memory use.
- [CLAUDE.md](CLAUDE.md): rules and technical notes for working in the repo (fixed decisions, pipeline details, result format).
- [MAP.md](MAP.md): this file, a one-line description of every file and folder.
- [train.py](train.py): the pipeline CLI. It downloads the dataset if needed, fine-tunes and evaluates, then appends one result to `results/results.jsonl`.
- [main.py](main.py): the Gradio web app that serves a trained checkpoint (`--weight`, required) and draws the detected boxes.
- [index.html](index.html): the results viewer page, which lists every run and shows its charts, with PDF export.
- [20261128-171241_train.pdf](20261128-171241_train.pdf): a report exported from the viewer for the 5-epoch Nano run (latest result).
- [pyproject.toml](pyproject.toml): project metadata and direct dependencies, managed with uv.
- [uv.lock](uv.lock): exact locked versions of every dependency, so installs are reproducible.
- [.python-version](.python-version): pins Python 3.14 for uv.
- [.gitignore](.gitignore): keeps the dataset, weights, Gradio output, `.env` and Python caches out of git.
- [LICENSE](LICENSE): the project's license.
- `.env`: your Roboflow API key (`ROBOFLOW_KEY`). Private, never committed.

## Folders

- [src/package_detect/](src/package_detect/): the pipeline code, installed as the `package_detect` package.
  - [\_\_init\_\_.py](src/package_detect/__init__.py): marks the folder as a package (docstring only).
  - [collect.py](src/package_detect/collect.py): downloads the pinned dataset version (Packages V4 v7) from Roboflow.
  - [finetune.py](src/package_detect/finetune.py): fine-tunes RF-DETR Nano and reads its per-epoch validation and loss curves.
  - [inference.py](src/package_detect/inference.py): loads checkpoints and scores the model on the test split (mAP, precision, recall).
  - [memory.py](src/package_detect/memory.py): logs memory every 30 seconds during training, to tell caching from leaks.
  - [results.py](src/package_detect/results.py): builds a result and appends it to `results/results.jsonl`.
- [results/](results/): run history.
  - [results.jsonl](results/results.jsonl): one line per run (metrics, curves, config). Append-only, committed.
- [viewer/](viewer/): the code behind `index.html`.
  - [app.js](viewer/app.js): loads `results.jsonl`, draws the charts and tables, and handles PDF export.
  - [style.css](viewer/style.css): screen and print styles, including the light print theme.
  - [vendor/chart.umd.min.js](viewer/vendor/chart.umd.min.js): a local copy of Chart.js 4.4.7, so the viewer works offline.
- [weight/](weight/): trained checkpoints, one folder per run (`weight/<run-name>/`). Kept in git via `.gitkeep`; contents ignored.
- [exploration/](exploration/): the original notebook, kept for reference.
  - [first-exploration.ipynb](exploration/first-exploration.ipynb): the first version of the pipeline (RF-DETR Base, Colab), which the scripts follow.
- [images/](images/): pictures used in the README.
  - [gradio.png](images/gradio.png): a screenshot of the Gradio app.
- `Packages-V4-7/`: the downloaded dataset (train/valid/test splits, COCO format). Git-ignored; recreated by `collect.py`.
- `.venv/`: the Python environment created by `uv sync`. Git-ignored.
- `__pycache__/`: Python's bytecode cache. Git-ignored.
