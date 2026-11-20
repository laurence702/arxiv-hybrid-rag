"""Done-check: exits 0 only if lint, tests, the retrieval gate and the docs checks all pass.

Writes verify-report/summary.md so nobody has to paste logs.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.eval import RetrievalEvaluator
from arxiv_rag.pipeline import HybridRAGPipeline

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "verify-report" / "summary.md"

# Floors for the full pipeline on the golden query set. Measured values sit above them.
THRESHOLDS = {"recall_at_1": 0.70, "recall_at_3": 0.90, "recall_at_5": 0.90, "mrr": 0.80}


def run(cmd: list[str]) -> tuple[bool, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-6:])
    return proc.returncode == 0, tail


def check_retrieval_gate() -> tuple[bool, str]:
    metrics = RetrievalEvaluator(load_benchmarks()).evaluate(HybridRAGPipeline(load_corpus()), 5)
    failures = [
        f"{name} {getattr(metrics, name):.3f} < {floor}"
        for name, floor in THRESHOLDS.items()
        if getattr(metrics, name) < floor
    ]
    return not failures, metrics.summary() + (
        "" if not failures else " | FAIL: " + "; ".join(failures)
    )


def check_docs_match_benchmarks() -> tuple[bool, str]:
    bench = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    run_id = re.search(r"Run id: `(bench-[\d-]+)`", bench)
    if not run_id:
        return False, "docs/benchmarks.md has no run id"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ok = run_id.group(1) in readme
    return (
        ok,
        f"README cites {run_id.group(1)}" if ok else f"README does not cite {run_id.group(1)}",
    )


def main() -> int:
    py = sys.executable
    steps = [
        ("ruff check", lambda: run([py, "-m", "ruff", "check", "."])),
        ("ruff format --check", lambda: run([py, "-m", "ruff", "format", "--check", "."])),
        ("pytest (fast and slow)", lambda: run([py, "-m", "pytest"])),
        ("retrieval gate", check_retrieval_gate),
        ("README cites current benchmark run", check_docs_match_benchmarks),
    ]
    rows, ok_all = [], True
    for name, fn in steps:
        ok, detail = fn()
        ok_all &= ok
        rows.append(
            f"| {name} | {'pass' if ok else 'FAIL'} | {detail.replace(chr(10), ' ')[:200]} |"
        )
    REPORT.parent.mkdir(exist_ok=True)
    body = (
        "# verify summary\n\n| Check | Result | Detail |\n|---|---|---|\n" + "\n".join(rows) + "\n"
    )
    REPORT.write_text(body, encoding="utf-8")
    print(body)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
