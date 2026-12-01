"""Command line entry point: ``python -m runner.cli run --episode ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT, load_dotenv
from .orchestrator import run_episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one episode")
    run.add_argument("--episode", required=True)
    run.add_argument("--runs-dir", default=str(ROOT / "runs"))
    run.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")

    if args.command == "run":
        result = run_episode(args.episode, Path(args.runs_dir), args.force)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["eval"]["status"] == "pass" else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
