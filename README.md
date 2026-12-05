# Applied Computing — ML Engineer Challenge

ML engineer take-home project: dataset tooling, model training/serving, API, and monitoring.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Python **3.12+** (pinned via `.python-version`)
- Docker & Docker Compose (for containerized services — coming soon)

## Getting started

From the repository root:

```bash
# 1. Install dependencies into .venv (from pyproject.toml / uv.lock)
uv sync

# 2. Download all challenge datasets into ./datasets
make download_all_datasets
```

Datasets already present under `datasets/<name>/` are skipped on re-run.

### Download a single dataset

```bash
uv run python scripts/download_datasets.py --dataset cifar100 --data-dir datasets
```

Available `--dataset` values: `cifar100`, `tiny_imagenet`, `coco_sample`, `test_images`, `all`.

## Project layout

```text
.
├── api/                 # FastAPI application
├── models/              # architectures/, data/, training/, train.py
├── configs/train/       # Classification experiment YAML configs
├── configs/transforms/  # Albumentations train/val recipes
├── tests/               # Test suite
├── monitoring/          # Prometheus / Grafana configs
├── scripts/             # Utility scripts (download, setup, docker helpers)
├── docs/                # Extra documentation
├── datasets/            # Downloaded data (gitignored)
├── Makefile             # Common developer commands
├── pyproject.toml       # Project metadata and dependencies
├── uv.lock              # Locked dependency versions
├── Dockerfile           # Application image
└── docker-compose.yml   # Service orchestration
```

## Make targets

| Command | Description |
|---------|-------------|
| `make download_all_datasets` | Create `datasets/` if needed and download all datasets |
| `make tests` | Run the pytest suite with coverage for `models`, `monitoring`, and `api` |
| `make train CONFIG=...` | Train from a YAML config (see Training) |
| `make format` | Format code with ruff |
| `make lint` | Run ruff + docstring coverage checks |
| `make docstrings` | Check docstring coverage (interrogate) |
| `make check-all` | Run format, lint, docstrings, and tests |

## Running tests

After `uv sync`, from the repository root:

```bash
make tests
```

This runs pytest under `tests/` and prints a terminal coverage report (`--cov-report=term-missing`) for `models`, `monitoring`, and `api`.

## Training

Training is config-driven: each experiment is a YAML file under `configs/train/`.

```bash
# Classification (ResNet / EfficientNet)
make train CONFIG=configs/train/resnet50_cifar100.yml
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml

# Or equivalently:
uv run python -m models.train --config configs/train/resnet50_cifar100.yml
```

Configs load as `ClassifyTrainConfig` (`resnet` / `efficientnet`) with freeze policy, datasets, Albumentations recipes, and optimizer/scheduler/AMP/grad-clip knobs. Each run copies the train config (and transform recipe) into `output_dir` and writes checkpoints plus `metrics.json`.

YOLO is available via `YoloModel` for inference on COCO sample images. Optional detection *training* is supported by `DetectTrainConfig` / `train_yolo` if you supply your own Ultralytics data YAML (`data.yolo_data_yaml`) with labels.

Supported classification dataset names: `cifar100`, `tiny_imagenet`, `image_folder`. CIFAR-100 uses `split: test` as validation (no official val split). Tiny ImageNet val is loaded from `val_annotations.txt`.

### Transform recipes

Classification transforms are Albumentations pipelines defined under `configs/transforms/` and referenced from the train YAML:

```yaml
data:
  image_size: 224
  transforms:
    recipe: imagenet_classify   # or cifar100_classify, or a path to a .yml
```

`$IMAGE_SIZE` in a recipe is replaced by `data.image_size`. Add new recipes by creating another YAML in `configs/transforms/` with `train:` / `val:` step lists.

### Training hyperparameters

Classification configs support mixed precision, gradient clipping, and LR scheduling under `train:`:

```yaml
train:
  mixed_precision:
    enabled: true
    dtype: float16          # float16 (uses GradScaler) | bfloat16
  grad_clip:
    enabled: true
    max_norm: 1.0
  scheduler:
    name: cosine            # cosine | step | plateau | none
    warmup_epochs: 2        # linear warmup before cosine
    eta_min: 0.00001
    # step: step_size, gamma
    # plateau: monitor, patience, factor, mode
```

Legacy scalars still work: `amp: true` and `grad_clip: 1.0`.

## Development notes

- Prefer `uv run <command>` (or activate `.venv`) so the project environment is used.
- Commit `uv.lock`; do not commit `datasets/`, `.venv/`, or model weight files (see `.gitignore`).
