# ML Engineer Challenge

.PHONY: download_all_datasets

download_all_datasets: ## Create datasets/ (if needed) and download all datasets
	mkdir -p datasets
	uv run python scripts/download_datasets.py --dataset all --data-dir datasets
