"""Rebuild workflow.json and load.csv for one or more run directories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.workflow import write_workflow  # noqa: E402


def iter_runs(paths: list[str]) -> list[Path]:
    runs: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if (path / "trace.jsonl").exists():
            runs.append(path)
            continue
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_dir() and (child / "trace.jsonl").exists():
                    runs.append(child)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="run directory or parent containing run directories")
    args = parser.parse_args(argv)
    runs = iter_runs(args.paths)
    if not runs:
        print("no run directories with trace.jsonl found")
        return 1
    for run_dir in runs:
        workflow = write_workflow(run_dir)
        summary = workflow["summary"]
        print(
            f"{run_dir}: {summary.get('node_count')} nodes, "
            f"{summary.get('edge_count')} edges, "
            f"eval={summary.get('eval_status')}, score={summary.get('score')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
