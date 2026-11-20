# 0005. Offline grounded answers; the provider template lives in a file

Status: accepted (2026-11-20)

## Context

An earlier client read provider API keys from the environment, built a prompt, then discarded
it and returned the offline answer. It looked like a live integration and was not one.

## Decision

Remove that client. `FakeLLMClient` produces a deterministic answer made of retrieved abstract
text with `[arXiv:...]` tags and a list of cited ids, so grounding is testable without a model.
`build_grounded_prompt` renders `arxiv_rag/templates/grounded_answer.txt` with each context tagged by
id, the seam a real provider client would use.

## What is deliberately excluded

* **A live provider client**: not built, so the README does not claim one. It would need retries,
  timeouts and recorded-response tests first.

## Consequences

* Answers are extractive, not generated. `grounded` is true only when at least one document was
  retrieved.
* No API key is read anywhere in the repo.
