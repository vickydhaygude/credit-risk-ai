.PHONY: install train test lint serve batch drift docker-up frontend web-dev

install:
	pip install -e ".[dev]"

train:
	python -m credit_risk.train

test:
	pytest

lint:
	ruff check src tests

serve:
	uvicorn credit_risk.api.app:app --reload --port 8000

batch:
	python -m credit_risk.batch --internal data/raw/case_study1.xlsx --input data/raw/case_study2.xlsx --output reports/scored.csv

drift:
	python -m credit_risk.monitor --internal data/raw/case_study1.xlsx --input data/raw/case_study2.xlsx --output reports/drift.json

docker-up:
	docker compose up --build

frontend:
	cd frontend && npm ci && npm run build

web-dev:
	cd frontend && npm run dev
