from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT / "scripts"))
sys.path.insert(0, str(CODE_ROOT))
import acceptance  # noqa: E402
from run_layout import resolve_run_dir  # noqa: E402
from runner.orchestrator import _copy_initial  # noqa: E402
from runner.tools import ToolRuntime, build_registry  # noqa: E402

AUDIT = CODE_ROOT.parent / "B1验收" / "验收核对.json"
BASE = CODE_ROOT / "runs" / "_reset_check"
REPORT = CODE_ROOT.parent / "B1验收" / "重置核对.json"


def remove_tree(path: Path) -> None:
    if not path.exists():
        return
    shutil.rmtree(path, ignore_errors=True)
    if not path.exists():
        return
    subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(path)], check=False)
    if path.exists():
        raise RuntimeError(f"cannot remove {path}")


def main() -> int:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    remove_tree(BASE)
    BASE.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in audit["episodes"]:
        episode_id = entry["episode_id"]
        task_id = entry["task_id"]
        task_path = CODE_ROOT / entry["task_path"]
        task = json.loads(task_path.read_text(encoding="utf-8"))
        initial = task_path.parent / "initial"
        canonical = resolve_run_dir(CODE_ROOT / "runs", episode_id) / "workspace"
        dirty = BASE / task_id / "dirty"
        clean = BASE / task_id / "clean"
        dirty.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            canonical,
            dirty,
            ignore=shutil.ignore_patterns("pytest-cache-files-*", ".pytest_cache"),
        )
        _copy_initial(initial, clean)
        options = task.get("tool_options") or {}
        registry = build_registry(dirty, initial, list(task["tools"]), options)
        runtime = ToolRuntime(
            dirty,
            allowed=list(task["tools"]),
            initial_source=initial,
            registry=registry,
            sampling=task.get("sampling") or {},
        )
        try:
            runtime.reset()
        finally:
            registry.close()
        dirty_state = acceptance.semantic_state(task_id, dirty)
        clean_state = acceptance.semantic_state(task_id, clean)
        row = {
            "episode_id": episode_id,
            "task_id": task_id,
            "dirty_state": dirty_state,
            "clean_state": clean_state,
            "matches": dirty_state == clean_state,
        }
        results.append(row)
        print(task_id, "PASS" if row["matches"] else "FAIL", dirty_state, clean_state)
    report = {
        "source": str(AUDIT),
        "task_count": len(results),
        "all_match": all(row["matches"] for row in results),
        "tasks": results,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ALL MATCH", report["all_match"])
    return 0 if report["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
