"""Write an operator decision for a running episode gate.

Example:
    python scripts/approve_gate.py runs/l1-penguins-001-deepseek-01 \
        --gate-id pi_review --decision approve --by operator --note "figures checked"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.human_gate import decision_path, write_decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="episode run directory, e.g. runs/<episode>")
    parser.add_argument("--gate-id", default="pi_review")
    parser.add_argument("--decision", choices=("approve", "reject", "edit"), required=True)
    parser.add_argument("--by", default="operator", help="anonymous approver id, e.g. H1")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    try:
        write_decision(args.run_dir, args.gate_id, args.decision, args.by, args.note)
        gate = decision_path(args.run_dir, args.gate_id)
    except ValueError as exc:
        parser.error(str(exc))
    print(gate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
