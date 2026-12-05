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
├── models/              # Training code and artifacts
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

## Development notes

- Prefer `uv run <command>` (or activate `.venv`) so the project environment is used.
- Commit `uv.lock`; do not commit `datasets/`, `.venv/`, or model weight files (see `.gitignore`).
