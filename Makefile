# ML Engineer Challenge

.PHONY: download_all_datasets lint format docstrings tests check-all train optimize benchmarks validate ab_test drift regression db-up db-down db-init dataset-seed dataset-list model-list run-list job-list api-dev api-up api-down

download_all_datasets: ## Create datasets/ (if needed) and download all datasets
	mkdir -p datasets
	uv run python scripts/download_datasets.py --dataset all --data-dir datasets

lint: ## Run ruff + docstring coverage on first-party packages
	uv run ruff check models api
	uv run ruff format --check models api
	uv run interrogate models api

format: ## Format code with ruff
	uv run ruff format models api

docstrings: ## Check docstring coverage (interrogate)
	uv run interrogate models api

tests: ## Run the pytest suite with coverage
	# Prefer ``coverage run`` over pytest-cov: the pytest-cov plugin can abort
	# with current torch/triton builds. Measure first-party packages only.
	uv run coverage run -m pytest tests/ -v
	uv run coverage report --include='models/*,monitoring/*,api/*' --show-missing --fail-under=90

train: ## Train from a YAML config (CONFIG=configs/train/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make train CONFIG=configs/train/resnet50_cifar100.yml"; exit 1; fi
	uv run python -m models.train --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

optimize: ## Export/quantize from a YAML config (CONFIG=configs/optimize/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make optimize CONFIG=configs/optimize/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.optimize --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

benchmarks: ## Aggregate MLflow optimize metrics into benchmarks/ comparison report
	uv run python -m models.benchmarks_report --output-dir benchmarks

validate: ## Release-gate validate from a YAML config (CONFIG=configs/validate/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make validate CONFIG=configs/validate/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.validate --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

ab_test: ## Offline A/B test from a YAML config (CONFIG=configs/ab_test/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make ab_test CONFIG=configs/ab_test/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.ab_test --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

drift: ## Drift detection vs validate reference (CONFIG=configs/drift/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make drift CONFIG=configs/drift/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.drift --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

regression: ## Performance regression vs production_ready (CONFIG=configs/regression/....yml; ALLOW_DIRTY=1 to permit a dirty tree)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make regression CONFIG=configs/regression/efficientnet_b0_tiny_imagenet.yml"; exit 1; fi
	uv run python -m models.regression --config $(CONFIG) $(if $(filter 1 true yes TRUE YES,$(ALLOW_DIRTY)),--allow-dirty,)

db-up: ## Start local Postgres (docker compose) and wait until healthy
	docker compose up -d --wait postgres

db-down: ## Stop local Postgres
	docker compose stop postgres

db-init: ## Create catalog tables (requires DATABASE_URL / configs/database.yml)
	uv run python -m models.db

dataset-seed: ## Register CIFAR-100, Tiny-ImageNet, and COCO sample catalog defaults
	uv run python -m models.dataset_cli seed

dataset-list: ## List registered datasets
	uv run python -m models.dataset_cli list

model-list: ## List registered model records
	uv run python -m models.model_cli list

run-list: ## List catalog training runs
	uv run python -m models.run_cli list

job-list: ## List catalog later-job runs (optimize/validate/A-B/drift/regression)
	uv run python -m models.job_cli list

api-dev: ## Run catalog API locally (uvicorn; expects Postgres on DATABASE_URL)
	uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

api-up: ## Build and start Compose postgres + catalog API (waits for healthy)
	docker compose up -d --build --wait api

api-down: ## Stop Compose catalog API (Postgres left running; use db-down to stop it)
	docker compose stop api

check-all: ## Run format, lint, docstrings, and tests
	$(MAKE) format
	$(MAKE) lint
	$(MAKE) docstrings
	$(MAKE) tests
