# Applied Computing — ML Engineer Challenge

ML engineer take-home project: dataset tooling, model training/serving, API, and monitoring.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Python **3.12+** (pinned via `.python-version`)
- Docker & Docker Compose (Postgres + catalog API)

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

`coco_sample` downloads COCO val2017 + annotations, keeps a 1000-image subset with YOLO labels, and writes `datasets/coco-sample/data.yaml` for YOLO INT8 calibration.

## Project layout

```text
.
├── api/                 # FastAPI application
├── models/
│   ├── architectures/   # ResNet / EfficientNet / YOLO wrappers
│   ├── data/            # Datasets + transforms
│   ├── training/        # Trainers + train configs
│   ├── optimization/    # Export, quantize, benchmark, report helpers
│   ├── validation/      # Release-gate metrics, gates, eval, pipeline
│   ├── mlflow_tracking/ # MLflow settings, client, registry, lineage helpers
│   ├── db/              # Postgres catalog settings, session, tables, repos
│   ├── dataset_cli.py   # Dataset catalog CLI (register / list / seed)
│   ├── run_cli.py       # Training-run catalog CLI (list / get)
│   ├── job_cli.py       # Later-job catalog CLI (list / get)
│   ├── train.py         # Training CLI
│   ├── optimize.py      # Optimize / export CLI
│   ├── validate.py      # Validate / release-gate CLI
│   ├── ab_test.py       # Offline A/B test CLI
│   ├── drift.py         # Drift detection CLI
│   ├── regression.py    # Performance regression CLI
│   └── benchmarks_report.py  # Aggregate export metrics
├── configs/train/       # Classification / detection train YAMLs
├── configs/optimize/    # Export / quantization YAMLs
├── configs/validate/    # Release-gate validate YAMLs
├── configs/ab_test/     # Offline A/B comparison YAMLs
├── configs/drift/       # Drift detection YAMLs
├── configs/regression/  # Performance regression YAMLs
├── configs/transforms/  # Albumentations train/val recipes
├── configs/mlflow.yml   # Local MLflow tracking + artifact store defaults
├── configs/database.yml # Operational catalog (Postgres) defaults
├── benchmarks/          # Aggregated comparison reports (make benchmarks)
├── tests/               # Test suite
├── scripts/             # Utility scripts (download, setup, docker helpers)
├── datasets/            # Downloaded data (gitignored)
├── models/artifacts/    # Train/export outputs (gitignored)
├── models/mlflow/       # Local MLflow DB + artifacts (gitignored)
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
| `make db-up` | Start local Postgres via Docker Compose |
| `make db-down` | Stop local Postgres |
| `make db-init` | Create catalog tables (`python -m models.db`); re-run after schema adds |
| `make dataset-seed` | Register CIFAR-100, Tiny-ImageNet, and COCO sample catalog defaults |
| `make dataset-list` | List registered datasets |
| `make model-list` | List registered model records |
| `make run-list` | List catalog training runs |
| `make job-list` | List catalog optimize/validate/A-B/drift/regression runs |
| `make api-up` | Build/start Compose `postgres` + catalog `api` (waits until healthy) |
| `make api-down` | Stop the Compose catalog API |
| `make api-dev` | Run catalog API on the host (`uvicorn` on port 8000) |
| `make tests` | Run the pytest suite with coverage for `models`, `monitoring`, and `api` |
| `make train CONFIG=...` | Train from a YAML config (see Training) |
| `make optimize CONFIG=...` | Export/quantize + per-artifact latency metrics |
| `make benchmarks` | Aggregate MLflow optimize metrics into `benchmarks/` |
| `make validate CONFIG=...` | Release-gate validate; set `production_ready` on pass |
| `make ab_test CONFIG=...` | Offline A/B (`production_ready` vs `challenger`); optional promote |
| `make drift CONFIG=...` | Drift vs passing validate reference (PSI / KS / chi-square) |
| `make regression CONFIG=...` | Quality + latency/size budgets vs `production_ready` |
| `make format` | Format code with ruff |
| `make lint` | Run ruff + docstring coverage checks |
| `make docstrings` | Check docstring coverage (interrogate) |
| `make check-all` | Run format, lint, docstrings, and tests |

## Running tests

After `uv sync`, from the repository root:

```bash
make tests
```

This runs `coverage run -m pytest` under `tests/`, then prints a terminal coverage report for `models`, `monitoring`, and `api`. Prefer this over `pytest --cov` with the current Torch stack (pytest-cov can abort during tracer startup).

## Training

Training is config-driven: each experiment is a YAML file under `configs/train/`.

Training jobs require Postgres. Download datasets, then register them (`make download_all_datasets && make db-up && make db-init && make dataset-seed`) and pin the catalog UUID in the train YAML.

```bash
# Classification (ResNet / EfficientNet)
make train CONFIG=configs/train/resnet50_cifar100.yml
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml

# Detection (YOLOv8n on the COCO sample catalog row)
make train CONFIG=configs/train/yolov8n_coco_sample.yml

# Or equivalently:
uv run python -m models.train --config configs/train/resnet50_cifar100.yml
```

```yaml
data:
  train_dataset:
    dataset_id: c726012c-7a30-5b42-9f9b-8b08e9779b7b  # cifar100@1 from dataset-seed
    split: train
  val_dataset:
    dataset_id: c61c706e-162f-5ef9-a8f1-62150d458ed9  # cifar100_test@1 from dataset-seed
    split: test
```

`name` / `root` / `slug` are rejected on train configs. Copy a new UUID from `make dataset-list` after registering a custom dataset. Shipped IDs are stable `uuid5` values created by `make dataset-seed` on a new catalog. Unknown train YAML keys are errors and fail before dataset lookup.

Configs load as `ClassifyTrainConfig` (`resnet` / `efficientnet`) with freeze policy, datasets, Albumentations recipes, and optimizer/scheduler/AMP/grad-clip knobs. Each run copies the train config (and transform recipe) into `output_dir` and writes checkpoints plus `metrics.json`.

`make train` also writes `submitted_config.yml` and `resolved_config.yml`, catalogs those bytes, snapshots dataset / recipe / YOLO `data.yaml` hashes, and inserts a `training_runs` row. A dirty git tree is refused unless you pass `--allow-dirty` (or `make train CONFIG=... ALLOW_DIRTY=1`). Dirty trees and missing git SHAs are stored with `reproducible=false`. List runs with `make run-list`. Re-run `make db-init` after pulling this schema.

After a successful train, the CLI also logs an MLflow run (`stage=train`), uploads config/metrics/`best.pt`, and registers a model version named after `experiment.name`. It prints `mlflow_run_id` and `models:/<name>/<version>`. Training does **not** set the `production_ready` alias. Tracking is always on (`mlflow.enabled: false` is rejected).

YOLO train configs use `data.dataset_id` for a `format=yolo` catalog row. The loader resolves that row to `data.yaml` under the registered root (`datasets/coco-sample` after download + seed).

Supported classification formats: `cifar100`, `tiny_imagenet`, `image_folder`. CIFAR-100 uses `split: test` as validation (no official val split). Tiny ImageNet val is loaded from `val_annotations.txt`.

### Transform recipes

Classification transforms are Albumentations pipelines defined under `configs/transforms/` and referenced from the train YAML:

```yaml
data:
  image_size: 224
  transforms:
    name: imagenet_classify   # or cifar100_classify
    version: "1"
```

`$IMAGE_SIZE` in a recipe is replaced by `data.image_size`. Each recipe YAML declares `name` and `version`. Train, validate, A/B, drift, regression, and classifier INT8 calibration configs must pin that pair; unknown pairs fail with the valid list. Changing train or val steps requires a version bump. Add a new recipe by creating another YAML in `configs/transforms/` with `name`, `version`, and `train:` / `val:` step lists. Extra recipe directories can be appended with `TRANSFORMS_DIRS` (colon-separated, same as `PATH`). Duplicate `name@version` files are rejected.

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

## Optimization (export / quantization)

Typical flow (train registers to MLflow; optimize loads that registered model):

```bash
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml

make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml
make optimize CONFIG=configs/optimize/resnet50_cifar100.yml
make optimize CONFIG=configs/optimize/yolov8n.yml
make benchmarks
```

Export ONNX (and optional INT8 / TensorRT) from a YAML under `configs/optimize/`:

```bash
make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml
# Or:
uv run python -m models.optimize --config configs/optimize/efficientnet_b0_tiny_imagenet.yml
# Override registry identity:
uv run python -m models.optimize \
  --config configs/optimize/efficientnet_b0_tiny_imagenet.yml \
  --model-uri models:/efficientnet_b0_tiny_imagenet/1
```

Optimize **requires** an MLflow model reference: `model.mlflow_model_uri` or `model.mlflow_model_name` (+ optional version/alias), or CLI `--model-uri`. Optional `model.weights_path` overrides the downloaded checkpoint with a local file. There is no pretrained / `<output_dir>/best.pt` fallthrough. Train and optimize always log to MLflow (`mlflow.enabled: false` is rejected). INT8 calibration pins a catalog `dataset_id` (classifiers use an eval split; YOLO jobs resolve `data.yaml` from a `format=yolo` row). Unknown YAML keys fail at load. `make optimize` writes `submitted_config.yml` / `resolved_config.yml` with git SHA, inserts a `job_runs` row, and hashes export ONNX/engines, reports, and the resolved checkpoint into the `files` table. Artifact hashing is scoped to `<output_dir>/export/` so leftover train files in a shared output dir are not cataloged as optimize outputs. A dirty git tree is refused unless you pass `--allow-dirty` (or `make optimize CONFIG=... ALLOW_DIRTY=1`). Artifacts are written under `<output_dir>/export/`:

- `model.onnx` — fp32 ONNX
- `model_int8.onnx` — ORT static INT8 (classifiers) or Ultralytics INT8 ONNX (YOLO)
- `model_fp16.engine` / `model_int8.engine` — TensorRT engines when CUDA + TensorRT/`trtexec` are available
- `manifest.json` — produced/skipped formats + environment metadata
- `export_metrics.json` — per-artifact size and inference latency for every produced format:
  - ONNX / ONNX INT8: median ORT latency (`latency_ms_cpu`, and `latency_ms_gpu` when CUDA EP is available)
  - TensorRT engines: GPU latency via `trtexec --loadEngine` (`latency_ms_gpu`) when TensorRT tooling is present

After export finishes, the CLI also prints a benchmark summary to the terminal. Latency collection is best-effort: if a runtime is unavailable for a given artifact, size is still recorded and the failure reason is stored under `latency_error` without failing the optimize run.

TensorRT **system** libraries and `trtexec` are outside uv package management (NVIDIA driver/CUDA/TensorRT install). If engines are requested but TensorRT/CUDA is missing, those formats are **skipped** (ONNX outputs still succeed) and reasons are recorded in `manifest.json`.

### Benchmarks report

After one or more optimize runs, aggregate metrics from MLflow into a comparison report:

```bash
make benchmarks
# Or:
uv run python -m models.benchmarks_report
```

The report reads only MLflow runs tagged `stage=optimize` (via `search_runs_by_stage`), reconstructing size/latency from logged `<stem>__size_mb` / `<stem>__latency_ms_*` metrics. When multiple optimize runs share the same `export_dir` + artifact, the newest run wins. Optimize still writes `export_metrics.json` next to the engines (and logs it as an MLflow artifact) for local inspection; that file is not used as a report input. Outputs include `run_id` and `model_uri` when available:

- `benchmarks/summary.json` — machine-readable rows
- `benchmarks/comparison.md` — Markdown table + fastest/smallest highlights
- `benchmarks/comparison.csv` — spreadsheet-friendly export

### Validate (release gate)

Re-score a registered checkpoint on a locked eval split and apply config gates:

```bash
make validate CONFIG=configs/validate/efficientnet_b0_tiny_imagenet.yml
# Or:
uv run python -m models.validate --config configs/validate/efficientnet_b0_tiny_imagenet.yml \
  --model-uri models:/efficientnet_b0_tiny_imagenet/1
```

Validate always re-infers (never copies train metrics). Eval datasets pin catalog `dataset_id`; YOLO validate resolves `data.yaml` from that row. Unknown YAML keys fail at load. Optional `artifacts: [pytorch, onnx, …]` also scores exports from the linked optimize run and checks `top1_drop`. On pass it logs `validation_passed=1` and sets the Postgres `production_ready` alias; on failure the CLI exits non-zero and leaves the alias alone. Validate, A/B, drift, and regression use the same submitted/resolved snapshots, `job_runs` rows, file hashes (including embedding `.npy` / `.npz` references), and dirty-tree gate as optimize. Re-run `make db-init` after pulling this schema so `job_runs` exists.

### A/B test

Compare two registry checkpoints on the same locked eval set:

```bash
make ab_test CONFIG=configs/ab_test/efficientnet_b0_tiny_imagenet.yml
```

Baseline defaults to catalog `production_ready`, candidate to `challenger` (set the challenger pin first via `model_cli promote --alias challenger` or the API). Classification uses McNemar on per-example top-1 correctness plus a bootstrap CI for macro-F1. The challenger wins only if quality gates pass, the primary metric improves, and `pvalue < alpha`. Set `promote: true` to move Postgres `production_ready` to the challenger (and clear `challenger`) when that rule passes.

### Drift detection

Compare the **current image window** to a locked **embedding reference**. The embedder is configured separately via `embedding_model` (pretrained encoder, `weights_path`, or registry URI) and is **not** tied to classifier `production_ready`. PCA is fit once per embedder (validate tagged with `embedding_model_uri`, or `reference.eval` bootstrap) and only transformed on the current window.

```bash
make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet.yml
```

Primary checks (PCA space): PSI (`psi_max`), KS (`ks_frac_failed`), and chi-square on soft-cluster assignments. Optional `prediction_model` enables secondary score drift. Any gated trip sets `drift_detected=1` and exits non-zero. Drift never moves registry aliases.

### Performance regression

Compare a **candidate** to **`production_ready`** on quality deltas and optimize latency/size budgets:

```bash
make regression CONFIG=configs/regression/efficientnet_b0_tiny_imagenet.yml
```

Baseline quality comes from the latest passing validate; the candidate is re-scored on the locked eval split. Latency/size come from each side’s optimize run. Any exceeded budget sets `regression_passed=0` and exits non-zero. Regression never moves registry aliases.

## Operational catalog (Postgres)

Postgres is the source of truth for datasets, model records, and predictions (catalog metadata and pointers only — not weight bytes). Defaults live in [`configs/database.yml`](configs/database.yml); override with `DATABASE_URL` / `DATABASE_ENABLED` (see [`.env.example`](.env.example)). A repo-root `.env` is loaded for unset keys so Compose and `make db-init` share credentials.

```bash
cp .env.example .env   # optional local overrides
make db-up             # docker compose up -d --wait postgres
make db-init           # create catalog tables (re-run after pulling new schema)
make dataset-seed      # register CIFAR-100, Tiny-ImageNet, and COCO sample defaults
make dataset-list
make api-up            # Compose API + Postgres → http://127.0.0.1:8000
# or: make api-dev     # host uvicorn (uses DATABASE_URL → localhost)
# Mutating routes require API_KEY (set it in .env).
curl -s http://127.0.0.1:8000/health | jq .
```

If `docker` fails with permission denied on `/var/run/docker.sock`, add your user to the `docker` group and open a new login shell (`newgrp docker` or log out/in).

Register a custom root and fetch it:

```bash
uv run python -m models.dataset_cli register \
  --slug my_cifar --format cifar100 --root datasets/cifar-100-python \
  --num-classes 100 --json

curl -s http://127.0.0.1:8000/datasets | jq .
curl -s 'http://127.0.0.1:8000/datasets/by-slug/cifar100?version=1' | jq .
```

`root_uri` values are stored as **absolute** paths. Unit tests use SQLite so CI does not require Docker. Helpers live in `models/db/` (`Dataset` table, repositories, `seed_default_datasets`, `normalize_uri`).

Dataset rows are append-only versions. Registering the same slug with identical bytes returns the existing `dataset_id`. Changed content keeps a requested free `version`, otherwise allocates N+1 and a new UUID; `make dataset-list` is the source for that id. Updates, deletes, and Postgres `TRUNCATE` are rejected. Resolve and train recompute `content_hash` and fail if the registered root changed on disk. Seed requires dataset roots to exist (`make download_all_datasets` first); `--allow-missing` skips absent defaults so a later seed after download can pin version 1 to the real bytes. CIFAR-100 seed creates separate `cifar100` (train) and `cifar100_test` (val) rows. Re-run `make db-init` after pulling this schema.

The catalog also keeps an append-only `files` table. `store_file` hashes a local path with SHA-256 and reuses an existing row for the same `(kind, sha256)`. Reuse is content-addressed: a second path with the same bytes returns the original row even if the first URI is gone. `verify_file` recomputes the digest of the stored URI and fails if those on-disk bytes changed. After `make train`, configs, recipes, `metrics.json`, and `best.pt` are hashed into this table. Re-run `make db-init` after pulling this schema so the `files` table, CHECK constraints, and immutability triggers exist.

Train, optimize, validate, A/B, drift, and regression configs must pin a catalog `dataset_id`. `name` / `root` / `slug` and YOLO path fallbacks such as `yolo_data_yaml` are rejected on those jobs.

```yaml
eval:
  dataset:
    dataset_id: 47f264f7-d233-5300-8efc-0dce8835673b  # tiny_imagenet@1
    split: val
```

Shipped configs pin seed IDs (`make dataset-seed`). YOLO jobs resolve `data.yaml` from the registered `format=yolo` root.

### Model records (Postgres SoT)

After `make train`, a `model_records` row is inserted with an absolute `artifact_uri` (weights pointer) and `artifact_file_id` for the hashed `best.pt`. The `training_runs` row keeps `config_file_id`, resolved config, dataset/recipe hashes, git SHA, and status. Validate / A/B promote set the `production_ready` alias **only in Postgres** (source of truth). Alias pins in stage YAML (`mlflow_model_alias`) resolve through the catalog, not the MLflow registry.

```bash
make model-list
uv run python -m models.model_cli promote --id <uuid> --alias production_ready
curl -s http://127.0.0.1:8000/models | jq .
```

### Predictions (inference logs)

After `make db-init` (creates the `predictions` table), log inference results keyed by catalog `model_id`. Retries with the same `idempotency_key` (or the same `(request_id, model_id)`) return the existing row instead of inserting a duplicate. Workers can call `models.db.predictions.log_prediction` without HTTP.

```bash
curl -s -X POST http://127.0.0.1:8000/predictions \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${API_KEY}" \
  -d '{"model_id":"<uuid>","idempotency_key":"req-1","prediction":{"label":3},"confidence":0.91,"latency_ms":12.5}' | jq .

curl -s 'http://127.0.0.1:8000/predictions?model_id=<uuid>' | jq .
```

### End-to-end checklist

```bash
make db-up && make db-init && make dataset-seed
make api-up
curl -s http://127.0.0.1:8000/health | jq .   # {"status":"ok","database":"ok"}

# Train inserts a model_records row (still logs MLflow as telemetry).
make train CONFIG=configs/train/efficientnet_b0_tiny_imagenet.yml
make model-list
MODEL_ID=$(uv run python -m models.model_cli list --json | jq -r '.[0].id')
uv run python -m models.model_cli promote --id "$MODEL_ID" --alias production_ready

curl -s -X POST http://127.0.0.1:8000/predictions \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${API_KEY}" \
  -d "{\"model_id\":\"$MODEL_ID\",\"idempotency_key\":\"e2e-1\",\"prediction\":{\"label\":0}}" | jq .
```

## MLflow tracking (foundation)

Experiment lineage uses [MLflow](https://mlflow.org/) Tracking + Model Registry for **observability**: run metadata, metrics, artifact blobs, and registered model **versions**. Postgres owns promotion aliases (`production_ready` / `challenger`). YAML under `configs/train/` and `configs/optimize/` remains the authoring interface for job knobs.

Defaults live in [`configs/mlflow.yml`](configs/mlflow.yml):

- Tracking DB: `sqlite:///models/mlflow/tracking.db`
- Artifact root: `models/mlflow/artifacts`
- Experiment name: `appliedcomputing-ml`

Override with `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`, `MLFLOW_EXPERIMENT_NAME`, or `MLFLOW_CONFIG_PATH`. Helpers live in `models/mlflow_tracking/` (`configure_mlflow`, `start_run`, `register_checkpoint`, `resolve_model_uri`). Train/optimize must not set `production_ready`; only a passing validate (or A/B promote) will, and only in Postgres. Validate also logs `validation_passed` (`1`/`0`) on the run.

`models/mlflow/` is gitignored. Train always logs/registers via `models.mlflow_tracking.stage_runs`; optimize always resolves a registry model and logs a `stage=optimize` run; validate re-scores on a locked eval set (`make validate CONFIG=...`).

## Development notes

- Prefer `uv run <command>` (or activate `.venv`) so the project environment is used.
- Commit `uv.lock`; do not commit `datasets/`, `.venv/`, or model weight files (see `.gitignore`).
- `models/artifacts/` is gitignored (checkpoints, ONNX, TensorRT engines). Re-run `make optimize` locally to regenerate export metrics, then `make benchmarks`.
- `benchmarks/summary.json`, `comparison.md`, and `comparison.csv` are small text reports and are fine to commit if you want the comparison checked in.
