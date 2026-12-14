"""Structural and deterministic-evaluation dry run for the eight L1 tasks."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.contracts import validate_task  # noqa: E402
from runner.eval import Evaluator  # noqa: E402
from runner.orchestrator import _copy_initial  # noqa: E402

TASKS = [
    "l1-penguins-001",
    "l1-iris-001",
    "l1-wine-001",
    "l1-gapminder-001",
    "l1-swe-001",
    "l1-swe-002",
    "l1-swe-003",
    "l1-swe-004",
]


def validate_checks(task: dict, task_dir: Path) -> None:
    checks = task.get("success_check") or []
    names = [str(item.get("name") or "") for item in checks]
    if len(names) != len(set(names)) or any(not name for name in names):
        raise AssertionError(f"{task_dir.name}: duplicate or empty check names")
    initial = task_dir / "initial"
    if not initial.is_dir():
        raise AssertionError(f"{task_dir.name}: missing initial directory")
    archive = initial / "repo.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as bundle:
            names_in_zip = set(bundle.namelist())
        for required in (".git/HEAD", "solution.py", "test_solution.py"):
            if required not in names_in_zip:
                raise AssertionError(f"{task_dir.name}: repo.zip missing {required}")
    else:
        for required in ("README.md", "data"):
            if not (initial / required).exists():
                raise AssertionError(f"{task_dir.name}: initial missing {required}")


def evaluate_initial(task: dict, task_dir: Path, workspace: Path) -> dict:
    _copy_initial(task_dir / "initial", workspace)
    return Evaluator(task.get("success_check", []), workspace).run()


def main() -> int:
    scratch_root = CODE_ROOT / "runs" / "_s4_dry_run"
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    scratch_root.mkdir(parents=True)
    rows = []
    try:
        for task_id in TASKS:
            task_dir = CODE_ROOT / "tasks" / task_id
            task_path = task_dir / "task.json"
            if not task_path.is_file():
                raise AssertionError(f"{task_id}: task.json missing")
            task = json.loads(task_path.read_text(encoding="utf-8"))
            validate_task(task, source=task_path)
            validate_checks(task, task_dir)
            source = Path(task["initial_state"]["source"])
            if not source.is_absolute():
                source = CODE_ROOT / source
            if not source.is_dir():
                raise AssertionError(f"{task_id}: initial state source missing")
            workspace = scratch_root / task_id
            first = evaluate_initial(task, task_dir, workspace)
            second = evaluate_initial(task, task_dir, workspace)
            def outcomes(result: dict) -> list[tuple]:
                return [
                    (c.get("name"), c.get("passed"), c.get("detail"), c.get("error"))
                    for c in result["checks"]
                ]

            deterministic = (
                outcomes(first) == outcomes(second)
                and first["status"] == second["status"]
                and first["score"] == second["score"]
            )
            if not deterministic:
                raise AssertionError(f"{task_id}: evaluation is not deterministic")
            if first["status"] == "pass":
                raise AssertionError(f"{task_id}: initial state already passes")
            rows.append({
                "task_id": task_id,
                "checks": len(task.get("success_check", [])),
                "initial_status": first["status"],
                "initial_score": first["score"],
                "deterministic": deterministic,
                "has_repo_zip": (task_dir / "initial" / "repo.zip").is_file(),
            })
    finally:
        if scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)
    print(json.dumps({"tasks": rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())