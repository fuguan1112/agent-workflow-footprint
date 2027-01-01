"""One-click deterministic reproduction of all M3-A / M3-B analysis reports and SVGs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = CODE_ROOT / "runs" / "analysis"

COMMANDS: tuple[tuple[str, list[str]], ...] = (
    ("compare_models_v3", ["scripts/compare_models.py", "--v3", "--seeds", "0", "1"]),
    ("blind_audit_cross_family", ["scripts/blind_audit.py", "--report-all"]),
    ("analyze_tool_pool", ["scripts/analyze_tool_pool.py"]),
    ("analyze_plan_divergence", ["scripts/analyze_plan_divergence.py"]),
    ("analyze_engine_coupling", ["scripts/analyze_engine_coupling.py"]),
)

EXPECTED_ARTIFACTS: tuple[str, ...] = (
    "model_comparison_v3.json",
    "model_comparison_v3.md",
    "fig6_cross_family_invariance_v3.svg",
    "blind_vs_guided_cross_family.json",
    "blind_vs_guided_cross_family.md",
    "fig8_blind_vs_guided_cross_family.svg",
    "tool_pool_cross_family.json",
    "tool_pool_cross_family.md",
    "fig7_tool_pool_cross_family.svg",
    "plan_divergence_report.json",
    "plan_divergence_report.md",
    "fig9_plan_divergence_matrix.svg",
    "engine_load_coupling.json",
    "engine_load_coupling.md",
    "fig10_engine_load_coupling.svg",
    "fig11_hitl_kv_simulation.svg",
    "fig12_hitl_kv_real_vllm.svg",
)


def reproduce_all(python_exe: str | None = None, code_root: Path = CODE_ROOT) -> dict[str, Any]:
    exe = python_exe or sys.executable
    steps: list[dict[str, Any]] = []
    for name, args in COMMANDS:
        proc = subprocess.run(
            [exe, *args],
            cwd=str(code_root),
            capture_output=True,
            text=True,
            check=False,
        )
        steps.append({"name": name, "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(f"{name} failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    analysis_dir = code_root / "runs" / "analysis"
    missing = [
        fn for fn in EXPECTED_ARTIFACTS
        if not (analysis_dir / fn).is_file() or (analysis_dir / fn).stat().st_size == 0
    ]
    return {
        "ok": len(missing) == 0,
        "steps_run": len(steps),
        "artifacts_verified": len(EXPECTED_ARTIFACTS) - len(missing),
        "missing": missing,
    }


def main() -> int:
    res = reproduce_all()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
