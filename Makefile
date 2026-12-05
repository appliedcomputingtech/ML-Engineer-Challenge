# ML Engineer Challenge

.PHONY: download_all_datasets lint format docstrings tests check-all train

download_all_datasets: ## Create datasets/ (if needed) and download all datasets
	mkdir -p datasets
	uv run python scripts/download_datasets.py --dataset all --data-dir datasets

lint: ## Run ruff + docstring coverage on first-party packages
	uv run ruff check models api
	uv run interrogate models api

format: ## Format code with ruff
	uv run ruff format models api

docstrings: ## Check docstring coverage (interrogate)
	uv run interrogate models api

tests: ## Run the pytest suite with coverage
	uv run pytest tests/ -v --cov=models --cov=monitoring --cov=api --cov-report=term-missing

train: ## Train from a YAML config (CONFIG=configs/train/....yml)
	@if [ -z "$(CONFIG)" ]; then echo "Usage: make train CONFIG=configs/train/resnet50_cifar100.yml"; exit 1; fi
	uv run python -m models.train --config $(CONFIG)

check-all: ## Run format, lint, docstrings, and tests
	$(MAKE) format
	$(MAKE) lint
	$(MAKE) docstrings
	$(MAKE) tests
