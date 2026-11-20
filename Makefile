# arxiv-hybrid-rag: one-command workflow.

PY := .venv/bin/python
.DEFAULT_GOAL := help
.PHONY: help bootstrap lint format test-fast test eval benchmark ask verify clean

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'
	@echo
	@echo "  First run:  make bootstrap && make verify"

bootstrap:  ## Create .venv and install pinned dependencies
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements-dev.txt

lint:  ## Ruff check and format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:  ## Apply ruff fixes and formatting
	$(PY) -m ruff check . --fix
	$(PY) -m ruff format .

test-fast:  ## Unit tests, no scale checks
	$(PY) -m pytest -m "not slow"

test:  ## All tests including scale checks
	$(PY) -m pytest

eval:  ## Recall@k and MRR on the golden queries
	$(PY) -m arxiv_rag.cli eval

benchmark:  ## Ablation and scale benchmark; rewrites docs/benchmarks.md
	PYTHONPATH=. $(PY) scripts/benchmark.py --write

ask:  ## Example grounded query
	$(PY) -m arxiv_rag.cli ask "How do late interaction models keep ranking fast?"

verify:  ## Done-check: lint, tests, retrieval gate, docs consistency (exit 0 = done)
	PYTHONPATH=. $(PY) scripts/verify.py

clean:  ## Remove caches and local reports
	rm -rf .pytest_cache .ruff_cache verify-report
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
