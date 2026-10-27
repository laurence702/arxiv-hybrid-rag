.PHONY: test eval ask all

test:
	.venv/bin/pytest -v

eval:
	.venv/bin/python -m arxiv_rag.cli eval

ask:
	.venv/bin/python -m arxiv_rag.cli ask "How does Reciprocal Rank Fusion combine ranking scores?"

all: test eval
