"""Structural, determinism, and scripted end-to-end verification for the 4 L2 tasks."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.contracts import validate_episode, validate_task  # noqa: E402
from runner.eval import Evaluator  # noqa: E402
from runner.orchestrator import _copy_initial, run_episode  # noqa: E402
from runner.tools import ToolRuntime, build_registry  # noqa: E402

L2_TASKS = (
    "l2-sciml-001",
    "l2-swe-multi-001",
    "l2-service-net-001",
    "l2-ops-cycle-001",
)


def verify_all(code_root: Path = CODE_ROOT, *, run_scripted: bool = True) -> dict[str, Any]:
    scratch = code_root / "runs" / "_l2_verify"
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    try:
        for task_id in L2_TASKS:
            tdir = code_root / "tasks" / task_id
            tpath = tdir / "task.json"
            task = json.loads(tpath.read_text(encoding="utf-8"))
            validate_task(task, source=tpath)

            init_ws = scratch / "_init" / task_id
            _copy_initial(tdir / "initial", init_ws)
            reg = build_registry(
                init_ws,
                tdir / "initial",
                task["tools"],
                tool_options=task.get("tool_options"),
            )
            try:
                rt = ToolRuntime(init_ws, allowed=task["tools"], initial_source=tdir / "initial", registry=reg)
                first = Evaluator(task["success_check"], init_ws, base_url_resolver=rt.base_url).run()
                second = Evaluator(task["success_check"], init_ws, base_url_resolver=rt.base_url).run()
            finally:
                reg.close()

            det = (first["status"], first["score"]) == (second["status"], second["score"])
            if not det or first["status"] == "pass":
                raise AssertionError(f"{task_id}: initial eval invalid (status={first['status']}, det={det})")

            ep_path = code_root / "episodes" / f"{task_id}-scripted-01.yaml"
            ep = json.loads(ep_path.read_text(encoding="utf-8"))
            validate_episode(ep, source=ep_path)

            row: dict[str, Any] = {
                "task_id": task_id,
                "checks": len(task["success_check"]),
                "initial_status": first["status"],
                "initial_score": first["score"],
                "deterministic": det,
                "has_repo_zip": (tdir / "initial" / "repo.zip").is_file(),
            }
            if task_id == "l2-swe-multi-001":
                with zipfile.ZipFile(tdir / "initial" / "repo.zip") as zf:
                    names = set(zf.namelist())
                if ".git/HEAD" not in names:
                    raise AssertionError("l2-swe-multi-001 repo.zip missing .git/HEAD")

            if run_scripted:
                res = run_episode(ep_path, runs_dir=scratch, force=True)
                ev = res.get("eval") or {}
                run_dir = Path(res["run_dir"])
                if ev.get("status") != "pass" or float(ev.get("score") or 0) != 1.0:
                    raise AssertionError(f"{task_id}: scripted smoke failed: {json.dumps(ev, ensure_ascii=False)}")
                for artifact in ("trace.jsonl", "workflow.json", "load.csv", "run_meta.json", "eval.json"):
                    if not (run_dir / artifact).is_file():
                        raise AssertionError(f"{task_id}: missing {artifact}")

                wf = json.loads((run_dir / "workflow.json").read_text(encoding="utf-8"))
                rework = (wf.get("derived") or {}).get("rework") or {}
                row["scripted_status"] = ev.get("status")
                row["scripted_score"] = ev.get("score")
                row["workflow_nodes"] = (wf.get("summary") or {}).get("node_count")
                row["rework_reasons"] = rework.get("reasons") or {}

                if task_id == "l2-service-net-001":
                    trace_text = (run_dir / "trace.jsonl").read_text(encoding="utf-8")
                    if "service_injected" not in trace_text:
                        raise AssertionError("l2-service-net-001: expected transient 503 service_injected event in trace")
                if task_id == "l2-ops-cycle-001":
                    if int((rework.get("reasons") or {}).get("stage_reopen") or 0) <= 0:
                        raise AssertionError("l2-ops-cycle-001: expected stage_reopen > 0 from cyclic loop")

            rows.append(row)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
    return {"ok": True, "tasks": rows}


def main() -> int:
    res = verify_all(CODE_ROOT, run_scripted=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
