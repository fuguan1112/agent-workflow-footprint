"""Write an operator decision for a running episode gate.

Example:
    python scripts/approve_gate.py runs/l1-penguins-001-deepseek-01 \
        --gate-id pi_review --decision approve --by operator --note "figures checked"
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="episode run directory, e.g. runs/<episode>")
    parser.add_argument("--gate-id", default="pi_review")
    parser.add_argument("--decision", choices=("approve", "reject", "edit"), required=True)
    parser.add_argument("--by", default="operator")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    gate = Path(args.run_dir).resolve() / "workspace" / "gates" / f"{args.gate_id}.json"
    gate.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gate_id": args.gate_id,
        "decision": args.decision,
        "by": args.by,
        "note": args.note,
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = gate.with_suffix(gate.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(gate)
    print(gate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
