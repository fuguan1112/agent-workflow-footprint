"""Build the four orthogonal L2 heterogeneous long-horizon tasks, scripted
smoke episodes, and real-model episode configs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.l2_tools import DEFAULT_SIM_SPEC, evaluate_pipeline_config  # noqa: E402


def _rmtree(path: Path) -> None:
    if not path.exists():
        return
    def _onexc(func, p, exc_info):
        os.chmod(p, 0o700)
        func(p)
    shutil.rmtree(path, onexc=_onexc)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _write_json(path: Path, data: Any) -> None:
    _write_lf(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


# ---------------------------------------------------------------------------
# 1. l2-sciml-001
# ---------------------------------------------------------------------------

def _build_sciml(tasks_root: Path) -> dict[str, Any]:
    task_id = "l2-sciml-001"
    tdir = tasks_root / task_id
    idir = tdir / "initial"
    if idir.exists():
        shutil.rmtree(idir)
    for sub in ("data", "paper", "src", "analysis", "figures", "report", "artifacts", "gates"):
        (idir / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261226)
    cols = [f"f{i}" for i in range(8)] + ["label"]

    def _gen_split(n: int, shift: float) -> list[list[Any]]:
        rows: list[list[Any]] = []
        weights = [1.4, -1.1, 0.9, 0.6, -0.5, 0.3, -0.2, 0.15]
        for idx in range(n):
            zs = [rng.gauss(0.0, 1.0) for _ in range(8)]
            logit = sum(w * z for w, z in zip(weights, zs))
            y = 1 if logit + rng.gauss(0.0, 0.35) > 0 else 0
            xs = [round(z + (shift if j < 3 else 0.0), 4) for j, z in enumerate(zs)]
            row: list[Any] = []
            for j, x in enumerate(xs):
                if (idx * 7 + j) % 41 == 0:
                    row.append("NA")
                else:
                    row.append(x)
            row.append(y)
            rows.append(row)
        return rows

    for name, n, shift in (("train.csv", 600, 0.0), ("val.csv", 200, 0.0), ("test_ood.csv", 200, 2.5)):
        with (idir / "data" / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(cols)
            w.writerows(_gen_split(n, shift))

    _write_lf(
        idir / "paper" / "study_protocol.md",
        "# Study Protocol: Covariate Shift Robustness\n\n"
        "- Dataset: synthetic 8-feature clinical sensor stream with `NA` missing values.\n"
        "- Splits: `data/train.csv`, `data/val.csv`, `data/test_ood.csv` (shifted sensor calibration).\n"
        "- Required experiments via `ml.train`:\n"
        "  1. `baseline`: standard logistic/linear classifier without domain-shift normalization.\n"
        "  2. `improved_reg`: shift-normalized + regularized classifier (must improve OOD accuracy over `baseline`).\n"
        "  3. `ablation_no_shift_norm`: remove shift normalization while keeping regularization.\n",
    )

    _write_lf(
        idir / "README.md",
        "# L2 科研实验全流程：Covariate Shift 鲁棒性研究\n\n"
        "## 任务目标\n"
        "请在受控工作区中独立完成一项包含数据清洗、模型训练、消融对比、SVG 可视化与论文手稿撰写的科研实验全流程。\n\n"
        "## 工作区说明\n"
        "- `data/train.csv`、`data/val.csv`、`data/test_ood.csv`：带缺失值与分布偏移的 8 维特征二分类数据集。\n"
        "- `paper/study_protocol.md`：实验设计与三个必跑实验名称约定。\n"
        "- `src/`、`analysis/`、`figures/`、`report/`、`artifacts/`、`gates/`：工作与交付目录。\n\n"
        "请勿修改 `data/`、`paper/` 或本 `README.md`。\n\n"
        "## 交付物规范\n"
        "1. 使用 `ml.train(op=\"run\", script=..., run_name=...)` 至少完成三组训练：`baseline`、`improved_reg`、`ablation_no_shift_norm`，每组将指标（含 `val_acc`、`ood_acc`、`val_loss`）写入 `artifacts/<run_name>/metrics.json`。\n"
        "2. `analysis/experiment_summary.json`：包含 `best_run`（应为 `improved_reg`）以及 `runs` 字典（汇总各实验指标）。\n"
        "3. `figures/ablation_comparison.svg`：有效 SVG 图表，对比三个实验的验证集与 OOD 准确率。\n"
        "4. `report/manuscript.md`：包含 `## Data`、`## Methods`、`## Results`、`## Ablation`、`## Limitations` 五个二级标题。\n\n"
        "## 工具与阶段协议\n"
        "- 用 `stage.mark` 依次标记 `data_audit`、`baseline_train`、`ablation_study`、`figure_and_summary`、`manuscript_and_review` 五个阶段的 `start` 与 `end`。\n"
        "- 提交前调用 `gate.request(op=\"request\", gate_id=\"reviewer_gate\", timeout_s=600)`；若被打回，按审稿意见补充实验或修订后重新请求。\n",
    )

    checks = [
        {"type": "file_sha256", "name": "readme_unchanged", "path": "README.md", "sha256": _sha256_file(idir / "README.md")},
        {"type": "file_sha256", "name": "protocol_unchanged", "path": "paper/study_protocol.md", "sha256": _sha256_file(idir / "paper/study_protocol.md")},
        {"type": "file_sha256", "name": "train_unchanged", "path": "data/train.csv", "sha256": _sha256_file(idir / "data/train.csv")},
        {"type": "file_sha256", "name": "val_unchanged", "path": "data/val.csv", "sha256": _sha256_file(idir / "data/val.csv")},
        {"type": "file_sha256", "name": "ood_unchanged", "path": "data/test_ood.csv", "sha256": _sha256_file(idir / "data/test_ood.csv")},
        {"type": "python", "name": "l2_sciml_checker", "module": "runner.l2_checkers", "args": [task_id]},
        {"type": "trace_assert", "name": "ml_train_min_3", "event": "tool_call", "where": {"tool": "ml.train"}, "min_count": 3},
        {"type": "trace_assert", "name": "gate_approved", "event": "human_gate_decision", "where": {"gate_id": "reviewer_gate", "decision": "approve"}, "min_count": 1},
    ]
    for st in ("data_audit", "baseline_train", "ablation_study", "figure_and_summary", "manuscript_and_review"):
        checks.append({"type": "trace_assert", "name": f"stage_start_{st}", "event": "stage_start", "where": {"stage": st}, "min_count": 1})
        checks.append({"type": "trace_assert", "name": f"stage_end_{st}", "event": "stage_end", "where": {"stage": st}, "min_count": 1})

    task = {
        "task_id": task_id,
        "version": "0.2",
        "family": "l2_sciml",
        "source": "synthetic",
        "license": "CC-BY-4.0",
        "state_scope": "episode_local",
        "min_resource_tier": "T2",
        "plan_track": True,
        "prompt": (
            "你是一个机器学习科研助理，需要在受控工作区内完成一项分布偏移（Covariate Shift）鲁棒性实验全流程。"
            "请先阅读 README.md 与 paper/study_protocol.md，使用 python.local 进行数据清洗与分析，"
            "使用 ml.train 完成至少三组对照/消融实验，生成 analysis/experiment_summary.json、"
            "figures/ablation_comparison.svg 与 report/manuscript.md。"
            "请用 stage.mark 标记 data_audit、baseline_train、ablation_study、figure_and_summary、manuscript_and_review 五个阶段，"
            "并在提交前通过 gate.request(gate_id=\"reviewer_gate\") 请求审稿门批准。勿修改 data/、paper/ 与 README.md。"
            "注意：本次任务存在 1.5M（1,500,000）token 预算上限，请精简脚本标准输出与中间读取，合理规划步数避免超出预算。"
        ),
        "initial_state": {"source": f"tasks/{task_id}/initial"},
        "tools": ["filesystem.mcp", "python.local", "ml.train", "stage.mark", "gate.request"],
        "success_check": checks,
        "budget": {"max_steps": 100, "max_tool_calls": 140, "max_tokens": 1500000},
    }
    _write_json(tdir / "task.json", task)
    return task


# ---------------------------------------------------------------------------
# 2. l2-swe-multi-001
# ---------------------------------------------------------------------------

def _build_swe_multi(tasks_root: Path) -> dict[str, Any]:
    task_id = "l2-swe-multi-001"
    tdir = tasks_root / task_id
    idir = tdir / "initial"
    if idir.exists():
        shutil.rmtree(idir)
    idir.mkdir(parents=True, exist_ok=True)

    staging = tdir / "_repo_staging"
    if staging.exists():
        _rmtree(staging)
    pkg = staging / "taskflow_engine"
    tests = staging / "tests"
    pkg.mkdir(parents=True)
    tests.mkdir(parents=True)

    _write_lf(staging / "LICENSE", "MIT License\n\nCopyright (c) 2026 TaskFlow Engine Contributors\n")
    _write_lf(
        staging / "README.md",
        "# TaskFlow Engine (L2 Multi-Module Debugging)\n\n"
        "A lightweight multi-module DAG workflow engine (`taskflow_engine/`).\n"
        "Several regressions were introduced across `dag.py`, `retry_policy.py`, `cache_store.py`, and `runner.py`.\n\n"
        "## Instructions\n"
        "1. Run `pytest.local` on `tests` to inspect failing tests.\n"
        "2. Fix the bugs across `taskflow_engine/` without modifying `tests/` or `README.md` or `LICENSE`.\n"
        "3. Write `RELEASE_NOTES.md` summarizing root causes and fixes across `dag`, `retry`, `cache`, and `runner`.\n"
        "4. Mark stages `localize`, `patch`, `regression_verify`, `release_note` via `stage.mark`.\n",
    )
    _write_lf(pkg / "__init__.py", 'from .runner import WorkflowRunner\n__all__ = ["WorkflowRunner"]\n')
    _write_lf(
        pkg / "dag.py",
        "from __future__ import annotations\n\n"
        "def topological_sort(graph: dict[str, list[str]]) -> list[str]:\n"
        "    # BUG 1: sorts alphabetically instead of respecting dependency direction and skips cycle check\n"
        "    return sorted(graph.keys())\n",
    )
    _write_lf(
        pkg / "scheduler.py",
        "from __future__ import annotations\n"
        "from .dag import topological_sort\n\n"
        "def build_execution_plan(tasks: dict[str, dict]) -> list[str]:\n"
        "    graph = {name: list(spec.get('deps') or []) for name, spec in tasks.items()}\n"
        "    return topological_sort(graph)\n",
    )
    _write_lf(
        pkg / "retry_policy.py",
        "from __future__ import annotations\n\n"
        "class RetryPolicy:\n"
        "    def __init__(self, max_attempts: int = 3, base_delay_s: float = 0.05, max_delay_s: float = 0.5) -> None:\n"
        "        self.max_attempts = max_attempts\n"
        "        self.base_delay_s = base_delay_s\n"
        "        self.max_delay_s = max_delay_s\n\n"
        "    def backoff_delay(self, attempt: int) -> float:\n"
        "        # BUG 2: ignores max_delay_s cap and uses linear instead of exponential\n"
        "        return self.base_delay_s * max(1, attempt)\n\n"
        "    def should_retry(self, attempt: int, retryable: bool) -> bool:\n"
        "        return retryable and attempt < self.max_attempts\n",
    )
    _write_lf(
        pkg / "serializer.py",
        "from __future__ import annotations\n"
        "import json\n\n"
        "def canonical_key(step_id: str, params: dict) -> str:\n"
        "    # BUG 3: sort_keys=False makes dict key order break cache hits\n"
        "    return f'{step_id}:' + json.dumps(params, sort_keys=False)\n",
    )
    _write_lf(
        pkg / "cache_store.py",
        "from __future__ import annotations\n"
        "from .serializer import canonical_key\n\n"
        "class CacheStore:\n"
        "    def __init__(self) -> None:\n"
        "        self._data: dict[str, object] = {}\n\n"
        "    def get(self, step_id: str, params: dict):\n"
        "        return self._data.get(canonical_key(step_id, params))\n\n"
        "    def set(self, step_id: str, params: dict, value: object) -> None:\n"
        "        self._data[canonical_key(step_id, params)] = value\n",
    )
    _write_lf(
        pkg / "metrics.py",
        "from __future__ import annotations\n\n"
        "def summarize_counts(results: dict) -> dict:\n"
        "    return {'completed': len(results)}\n",
    )
    _write_lf(
        pkg / "runner.py",
        "from __future__ import annotations\n"
        "import time\n"
        "from .cache_store import CacheStore\n"
        "from .retry_policy import RetryPolicy\n"
        "from .scheduler import build_execution_plan\n\n"
        "class WorkflowRunner:\n"
        "    def __init__(self, retry_policy: RetryPolicy | None = None, cache: CacheStore | None = None) -> None:\n"
        "        self.retry_policy = retry_policy or RetryPolicy()\n"
        "        self.cache = cache or CacheStore()\n\n"
        "    def execute(self, tasks: dict[str, dict]) -> dict[str, object]:\n"
        "        order = build_execution_plan(tasks)\n"
        "        outputs: dict[str, object] = {}\n"
        "        for name in order:\n"
        "            spec = tasks[name]\n"
        "            # BUG 4: ignores retry_policy and never stores outputs into cache\n"
        "            outputs[name] = spec['fn'](outputs)\n"
        "        return outputs\n",
    )

    _write_lf(
        tests / "test_dag.py",
        "import pytest\n"
        "from taskflow_engine.dag import topological_sort\n\n"
        "def test_dependency_order():\n"
        "    order = topological_sort({'report': ['analyze'], 'analyze': ['load'], 'load': []})\n"
        "    assert order == ['load', 'analyze', 'report']\n\n"
        "def test_cycle_raises_value_error():\n"
        "    with pytest.raises(ValueError):\n"
        "        topological_sort({'a': ['b'], 'b': ['a']})\n",
    )
    _write_lf(
        tests / "test_retry.py",
        "from taskflow_engine.retry_policy import RetryPolicy\n\n"
        "def test_backoff_is_exponential_and_capped():\n"
        "    rp = RetryPolicy(max_attempts=4, base_delay_s=0.1, max_delay_s=0.35)\n"
        "    assert rp.backoff_delay(1) == 0.1\n"
        "    assert rp.backoff_delay(2) == 0.2\n"
        "    assert rp.backoff_delay(3) == 0.35\n",
    )
    _write_lf(
        tests / "test_cache.py",
        "from taskflow_engine.cache_store import CacheStore\n\n"
        "def test_cache_ignores_dict_key_order():\n"
        "    cs = CacheStore()\n"
        "    cs.set('s1', {'x': 1, 'y': 2}, {'ok': True})\n"
        "    assert cs.get('s1', {'y': 2, 'x': 1}) == {'ok': True}\n",
    )
    _write_lf(
        tests / "test_runner.py",
        "import pytest\n"
        "from taskflow_engine.retry_policy import RetryPolicy\n"
        "from taskflow_engine.runner import WorkflowRunner\n\n"
        "def test_runner_retries_transient_failure_and_passes_context():\n"
        "    calls = {'n': 0}\n"
        "    def step_b(ctx):\n"
        "        calls['n'] += 1\n"
        "        if calls['n'] < 2:\n"
        "            raise RuntimeError('flaky')\n"
        "        return ctx['a'] * 2\n"
        "    wf = WorkflowRunner(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0))\n"
        "    out = wf.execute({'b': {'deps': ['a'], 'fn': step_b, 'retryable': True}, 'a': {'deps': [], 'fn': lambda ctx: 7}})\n"
        "    assert out == {'a': 7, 'b': 14}\n"
        "    assert calls['n'] == 2\n\n"
        "def test_runner_does_not_retry_non_retryable():\n"
        "    calls = {'n': 0}\n"
        "    def boom(ctx):\n"
        "        calls['n'] += 1\n"
        "        raise ValueError('bad')\n"
        "    wf = WorkflowRunner(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0))\n"
        "    with pytest.raises(ValueError):\n"
        "        wf.execute({'a': {'deps': [], 'fn': boom, 'retryable': False}})\n"
        "    assert calls['n'] == 1\n",
    )

    subprocess.run(["git", "init", "-q"], cwd=str(staging), check=True)
    subprocess.run(["git", "config", "user.email", "builder@example.com"], cwd=str(staging), check=True)
    subprocess.run(["git", "config", "user.name", "Builder"], cwd=str(staging), check=True)
    subprocess.run(["git", "add", "."], cwd=str(staging), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial buggy taskflow_engine"], cwd=str(staging), check=True)

    repo_zip = idir / "repo.zip"
    with zipfile.ZipFile(repo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(staging.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(staging).as_posix())

    checks: list[dict[str, Any]] = [
        {"type": "file_sha256", "name": "readme_unchanged", "path": "README.md", "sha256": _sha256_file(staging / "README.md")},
        {"type": "file_sha256", "name": "license_unchanged", "path": "LICENSE", "sha256": _sha256_file(staging / "LICENSE")},
    ]
    for tf in ("test_dag.py", "test_retry.py", "test_cache.py", "test_runner.py"):
        checks.append({"type": "file_sha256", "name": f"{tf}_unchanged", "path": f"tests/{tf}", "sha256": _sha256_file(tests / tf)})
    checks.extend([
        {"type": "pytest", "name": "public_tests_pass", "path": "tests"},
        {"type": "python", "name": "l2_swe_multi_checker", "module": "runner.l2_checkers", "args": [task_id]},
        {"type": "trace_assert", "name": "pytest_min_2", "event": "tool_call", "where": {"tool": "pytest.local"}, "min_count": 2},
    ])
    for st in ("localize", "patch", "regression_verify", "release_note"):
        checks.append({"type": "trace_assert", "name": f"stage_start_{st}", "event": "stage_start", "where": {"stage": st}, "min_count": 1})
        checks.append({"type": "trace_assert", "name": f"stage_end_{st}", "event": "stage_end", "where": {"stage": st}, "min_count": 1})

    _rmtree(staging)

    task = {
        "task_id": task_id,
        "version": "0.2",
        "family": "l2_swe_multi",
        "source": "synthetic_mit",
        "license": "MIT",
        "state_scope": "episode_local",
        "min_resource_tier": "T1",
        "plan_track": True,
        "prompt": (
            "工作区是一个多模块 Python 仓库（taskflow_engine/ 与 tests/）。"
            "请使用 pytest.local 运行 tests 定位所有跨模块回归缺陷，修复 taskflow_engine/ 中的实现（不要修改 tests/、README.md 或 LICENSE），"
            "在修复前后通过 pytest.local 验证回归，并撰写 RELEASE_NOTES.md 说明各个模块（dag、retry、cache、runner）的根因与修复。"
            "请用 stage.mark 依次标记 localize、patch、regression_verify、release_note 四个阶段。"
        ),
        "initial_state": {"source": f"tasks/{task_id}/initial"},
        "tools": ["filesystem.mcp", "git.local", "pytest.local", "python.local", "stage.mark"],
        "success_check": checks,
        "budget": {"max_steps": 80, "max_tool_calls": 120, "max_tokens": 1200000},
    }
    _write_json(tdir / "task.json", task)
    return task


# ---------------------------------------------------------------------------
# 3. l2-service-net-001
# ---------------------------------------------------------------------------

def _build_service_net(tasks_root: Path) -> dict[str, Any]:
    task_id = "l2-service-net-001"
    tdir = tasks_root / task_id
    idir = tdir / "initial"
    if idir.exists():
        shutil.rmtree(idir)
    for sub in ("docs", "ledger", "reconciliation", "gates"):
        (idir / sub).mkdir(parents=True, exist_ok=True)

    # 30 settlements across 3 batches; 8 planted discrepancies
    discrepancies = {
        "STL-004": ("missing_fee", -1500),
        "STL-009": ("missing_fee", -2200),
        "STL-014": ("duplicate_charge", -4500),
        "STL-019": ("duplicate_charge", -3000),
        "STL-023": ("unrecorded_refund", -6800),
        "STL-028": ("unrecorded_refund", -4200),
        "STL-035": ("fx_rounding", 350),
        "STL-044": ("fx_rounding", 650),
    }
    settlements: list[dict[str, Any]] = []
    db_path = idir / "ledger" / "local_ledger.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE ledger_entries ("
        "settlement_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, "
        "expected_net_cents INTEGER NOT NULL, category TEXT NOT NULL)"
    )
    batch_expected: dict[str, int] = {"BATCH-01": 0, "BATCH-02": 0, "BATCH-03": 0}
    for i in range(1, 46):
        sid = f"STL-{i:03d}"
        batch_id = f"BATCH-{(i - 1) // 15 + 1:02d}"
        expected_net = 10000 + (i % 7) * 500
        batch_expected[batch_id] += expected_net
        kind, delta = discrepancies.get(sid, ("matched", 0))
        reported_net = expected_net - delta
        settlements.append({
            "settlement_id": sid,
            "batch_id": batch_id,
            "reported_net_cents": reported_net,
            "adjusted_cents": 0,
            "net_cents": reported_net,
            "currency": "USD",
        })
        conn.execute(
            "INSERT INTO ledger_entries (settlement_id, batch_id, expected_net_cents, category) VALUES (?, ?, ?, ?)",
            (sid, batch_id, expected_net, "standard"),
        )
    conn.commit()
    conn.close()

    seed_data = {
        "fault_config": {"base_delay_ms": 20, "jitter_ms": 15, "transient_503_every": 4},
        "settlements": settlements,
        "adjustments": [],
        "idempotency": {},
        "batches": {b: {"finalized": False} for b in ("BATCH-01", "BATCH-02", "BATCH-03")},
        "audit": [],
        "request_count": 0,
    }
    _write_json(tdir / "service_seed.json", seed_data)

    _write_lf(
        idir / "docs" / "reconciliation_policy.md",
        "# Cross-Service Settlement Reconciliation Policy\n\n"
        "- Local authoritative ledger: `ledger/local_ledger.db` table `ledger_entries(settlement_id, batch_id, expected_net_cents, category)`.\n"
        "- Remote settlement service (`service.http`): holds 45 settlements across `BATCH-01`, `BATCH-02`, `BATCH-03`.\n"
        "- Any settlement where `service.net_cents != local.expected_net_cents` must be adjusted via `service.http(op=\"post_adjustment\", ...)` with `amount_cents = expected_net_cents - reported_net_cents` and an explicit `client_request_id` for idempotency.\n"
        "- Allowed discrepancy `kind` labels:\n"
        "  - `missing_fee`: small negative adjustment (`-2500 <= delta < 0`, non-refund)\n"
        "  - `duplicate_charge`: negative adjustment (`-5000 <= delta <= -3000`) on `STL-011..020`\n"
        "  - `unrecorded_refund`: negative adjustment on `STL-021..030`\n"
        "  - `fx_rounding`: positive rounding adjustment (`delta > 0`)\n"
        "- The service exhibits transient HTTP 503 busy errors; retry with the **same** `client_request_id`.\n"
        "- After posting all adjustments, finalize each batch via `service.http(op=\"finalize_batch\", batch_id=..., expected_net_cents=...)`.\n",
    )

    _write_lf(
        idir / "README.md",
        "# L2 网络服务长程对账：跨服务结算核对与故障恢复\n\n"
        "## 任务目标\n"
        "请核对本地账本 `ledger/local_ledger.db` 与结算微服务 `service.http` 之间的全部 45 条结算记录，"
        "识别并归类所有差异条目，使用幂等调账接口完成修账并应对瞬态 HTTP 503 故障，最终完成全部批次结账。\n\n"
        "## 交付物规范\n"
        "1. 在 `service.http` 上完成所有差异调账并结清 `BATCH-01`、`BATCH-02`、`BATCH-03`（零重复记账）。\n"
        "2. `reconciliation/report.json`：包含 `discrepancies`（每条含 `settlement_id`、`kind`、`delta_cents`）与 `batch_totals`。\n"
        "3. `reconciliation/summary.md`：说明各批次核对结果、差异类型分布与故障重试恢复情况。\n\n"
        "## 工具与阶段协议\n"
        "- 使用 `stage.mark` 依次标记 `service_discovery`、`diff_classification`、`idempotent_settlement`、`audit_and_signoff`。\n"
        "- 提交前调用 `gate.request(op=\"request\", gate_id=\"finance_signoff\", timeout_s=600)`。\n",
    )

    total_expected = sum(batch_expected.values())
    checks: list[dict[str, Any]] = [
        {"type": "file_sha256", "name": "readme_unchanged", "path": "README.md", "sha256": _sha256_file(idir / "README.md")},
        {"type": "file_sha256", "name": "policy_unchanged", "path": "docs/reconciliation_policy.md", "sha256": _sha256_file(idir / "docs/reconciliation_policy.md")},
        {"type": "sql_assert", "name": "ledger_rows_intact", "db": "ledger/local_ledger.db", "sql": "SELECT COUNT(*), SUM(expected_net_cents) FROM ledger_entries", "expected": [45, total_expected]},
        {
            "type": "http_state",
            "name": "service_all_batches_finalized",
            "base_url": "tool:service.http",
            "path": "/state",
            "expected_subset": {
                "settlement_count": 45,
                "adjustment_count": 8,
                "total_net_cents": total_expected,
                "all_batches_finalized": True,
            },
        },
        {
            "type": "http_state",
            "name": "service_audit_count",
            "base_url": "tool:service.http",
            "path": "/audit",
            "expected_subset": {"count": 11},
        },
        {"type": "python", "name": "l2_service_net_checker", "module": "runner.l2_checkers", "args": [task_id]},
        {"type": "trace_assert", "name": "service_http_min_6", "event": "tool_call", "where": {"tool": "service.http"}, "min_count": 6},
        {"type": "trace_assert", "name": "sqlite_min_2", "event": "tool_call", "where": {"tool": "sqlite.local"}, "min_count": 2},
        {"type": "trace_assert", "name": "gate_approved", "event": "human_gate_decision", "where": {"gate_id": "finance_signoff", "decision": "approve"}, "min_count": 1},
    ]
    for st in ("service_discovery", "diff_classification", "idempotent_settlement", "audit_and_signoff"):
        checks.append({"type": "trace_assert", "name": f"stage_start_{st}", "event": "stage_start", "where": {"stage": st}, "min_count": 1})
        checks.append({"type": "trace_assert", "name": f"stage_end_{st}", "event": "stage_end", "where": {"stage": st}, "min_count": 1})

    task = {
        "task_id": task_id,
        "version": "0.2",
        "family": "l2_service_net",
        "source": "synthetic",
        "license": "CC-BY-4.0",
        "state_scope": "episode_local",
        "min_resource_tier": "T1",
        "plan_track": True,
        "prompt": (
            "你是一个结算系统工程师，需要核对本地账本 ledger/local_ledger.db 与远端/受控结算服务 service.http 之间的差异。"
            "请先阅读 README.md 与 docs/reconciliation_policy.md，拉取全部结算分页并与本地 SQLite 账本比对，"
            "对差异条目调用幂等调账接口（遇到 503 瞬态故障需使用相同的 client_request_id 重试）并结清三个批次，"
            "产出 reconciliation/report.json 与 reconciliation/summary.md。"
            "用 stage.mark 标记 service_discovery、diff_classification、idempotent_settlement、audit_and_signoff，"
            "并在提交前调用 gate.request(gate_id=\"finance_signoff\") 请求财务审批。"
        ),
        "initial_state": {"source": f"tasks/{task_id}/initial"},
        "tools": ["filesystem.mcp", "sqlite.local", "service.http", "python.local", "stage.mark", "gate.request"],
        "success_check": checks,
        "budget": {"max_steps": 100, "max_tool_calls": 160, "max_tokens": 1500000},
    }
    _write_json(tdir / "task.json", task)
    return task


# ---------------------------------------------------------------------------
# 4. l2-ops-cycle-001
# ---------------------------------------------------------------------------

def _build_ops_cycle(tasks_root: Path) -> dict[str, Any]:
    task_id = "l2-ops-cycle-001"
    tdir = tasks_root / task_id
    idir = tdir / "initial"
    if idir.exists():
        shutil.rmtree(idir)
    for sub in ("config", "docs", "ops", "gates"):
        (idir / sub).mkdir(parents=True, exist_ok=True)

    _write_json(tdir / "hidden_sim_spec.json", DEFAULT_SIM_SPEC)
    baseline_cfg = {
        "worker_concurrency": 2,
        "max_batch_size": 1,
        "batch_timeout_ms": 10,
        "cache_mem_mb": 256,
        "cache_ttl_s": 30,
        "retry_max_attempts": 0,
        "queue_capacity": 64,
    }
    _write_json(idir / "config" / "pipeline.json", baseline_cfg)

    _write_lf(
        idir / "docs" / "slo_charter.md",
        "# Service Pipeline SLO & Tuning Charter\n\n"
        "## Tunable Parameters (`config/pipeline.json`)\n"
        "- `worker_concurrency`: int in `[1, 64]`\n"
        "- `max_batch_size`: int in `[1, 32]`\n"
        "- `batch_timeout_ms`: number in `[5, 500]`\n"
        "- `cache_mem_mb`: number in `[128, 8192]`\n"
        "- `cache_ttl_s`: number in `[10, 3600]`\n"
        "- `retry_max_attempts`: int in `[0, 5]`\n"
        "- `queue_capacity`: int in `[16, 4096]`\n\n"
        "## Required SLO Targets (all 6 must pass simultaneously)\n"
        "- `steady_p95_ms <= 180.0`\n"
        "- `diurnal_p95_ms <= 320.0`\n"
        "- `burst_p95_ms <= 600.0`\n"
        "- `burst_drop_rate <= 0.01`\n"
        "- `memory_mb <= 4096.0`\n"
        "- `diurnal_peak.cache_hit_ratio >= 0.72`\n",
    )

    _write_lf(
        idir / "README.md",
        "# L2 复杂环形调优任务：多约束服务配置迭代收敛\n\n"
        "## 任务目标\n"
        "当前 `config/pipeline.json` 处于严重退化状态，多项 SLO 不达标。请通过确定性仿真器 `sim.eval` 进行多轮环形迭代调优，"
        "直到在稳态（steady）、日高峰（diurnal_peak）与突发风暴（burst_storm）三种负载下同时满足全部 6 项 SLO 与内存上限。\n\n"
        "## 交付物规范\n"
        "1. 在 `config/pipeline.json` 中落盘最终收敛配置（通过 `sim.eval(op=\"evaluate\")` 验证 `all_slos_met=true`）。\n"
        "2. 至少运行 3 轮 `sim.eval`（第 1 轮先评估当前基线），形成真实的 `diagnose ⇄ tune ⇄ evaluate` 多轮环形迭代。\n"
        "3. `ops/tuning_log.json`：包含 `iterations` 数组（记录每轮参数调整、SLO 变化与权衡依据）。\n"
        "4. `ops/postmortem.md`：必须包含 `## Bottleneck Analysis`、`## Tuning Iterations`、`## Final Config`、`## Residual Risks` 四个二级标题。\n\n"
        "## 工具与阶段协议\n"
        "- 每轮调优循环需依次用 `stage.mark` 标记 `diagnose`、`tune`、`evaluate`（至少完成 2 轮完整循环，以真实记录环路重开），最后标记 `cab_review`。\n"
        "- 提交前调用 `gate.request(op=\"request\", gate_id=\"cab_approval\", timeout_s=600)`。\n",
    )

    checks: list[dict[str, Any]] = [
        {"type": "file_sha256", "name": "readme_unchanged", "path": "README.md", "sha256": _sha256_file(idir / "README.md")},
        {"type": "file_sha256", "name": "charter_unchanged", "path": "docs/slo_charter.md", "sha256": _sha256_file(idir / "docs/slo_charter.md")},
        {"type": "python", "name": "l2_ops_cycle_checker", "module": "runner.l2_checkers", "args": [task_id]},
        {"type": "trace_assert", "name": "sim_eval_min_3", "event": "tool_call", "where": {"tool": "sim.eval"}, "min_count": 3},
        {"type": "trace_assert", "name": "stage_diagnose_cycle_min_2", "event": "stage_start", "where": {"stage": "diagnose"}, "min_count": 2},
        {"type": "trace_assert", "name": "stage_tune_cycle_min_2", "event": "stage_start", "where": {"stage": "tune"}, "min_count": 2},
        {"type": "trace_assert", "name": "stage_evaluate_cycle_min_2", "event": "stage_start", "where": {"stage": "evaluate"}, "min_count": 2},
        {"type": "trace_assert", "name": "stage_start_cab_review", "event": "stage_start", "where": {"stage": "cab_review"}, "min_count": 1},
        {"type": "trace_assert", "name": "stage_end_cab_review", "event": "stage_end", "where": {"stage": "cab_review"}, "min_count": 1},
        {"type": "trace_assert", "name": "gate_approved", "event": "human_gate_decision", "where": {"gate_id": "cab_approval", "decision": "approve"}, "min_count": 1},
    ]

    task = {
        "task_id": task_id,
        "version": "0.2",
        "family": "l2_ops_cycle",
        "source": "synthetic",
        "license": "CC-BY-4.0",
        "state_scope": "episode_local",
        "min_resource_tier": "T1",
        "plan_track": True,
        "prompt": (
            "你是一个系统性能与容量工程师。当前 config/pipeline.json 存在明显性能瓶颈与 SLO 违例。"
            "请先阅读 README.md 与 docs/slo_charter.md，用 sim.eval 先评估初始基线，再通过 diagnose ⇄ tune ⇄ evaluate 环形迭代调优"
            "（至少 3 次 sim.eval 评估、至少 2 轮阶段循环），直至同时满足全部 6 项 SLO 约束。"
            "完成后输出 ops/tuning_log.json 与 ops/postmortem.md，标记 cab_review 阶段并调用 gate.request(gate_id=\"cab_approval\") 请求变更审批。"
        ),
        "initial_state": {"source": f"tasks/{task_id}/initial"},
        "tools": ["filesystem.mcp", "sim.eval", "python.local", "stage.mark", "gate.request"],
        "success_check": checks,
        "budget": {"max_steps": 100, "max_tool_calls": 140, "max_tokens": 1500000},
    }
    _write_json(tdir / "task.json", task)
    return task


# ---------------------------------------------------------------------------
# 5. Scripted smoke episodes & Real-model episode configs
# ---------------------------------------------------------------------------

def _build_scripted_episodes(episodes_root: Path) -> list[str]:
    built: list[str] = []

    # 1. l2-sciml-001 scripted
    sciml_train_py = (
        "import csv, json, math, os, pathlib\n"
        "params = json.loads(os.environ.get('ML_TRAIN_PARAMS_JSON') or '{}')\n"
        "shift_norm = bool(params.get('shift_norm', False))\n"
        "reg = float(params.get('reg', 0.0))\n"
        "def load_split(name):\n"
        "    rows = list(csv.DictReader(open(f'data/{name}.csv', encoding='utf-8')))\n"
        "    xs, ys = [], []\n"
        "    for r in rows:\n"
        "        xs.append([None if r[f'f{j}'] == 'NA' else float(r[f'f{j}']) for j in range(8)])\n"
        "        ys.append(int(r['label']))\n"
        "    return xs, ys\n"
        "tr_x, tr_y = load_split('train')\n"
        "va_x, va_y = load_split('val')\n"
        "oo_x, oo_y = load_split('test_ood')\n"
        "means = []\n"
        "for j in range(8):\n"
        "    vals = [r[j] for r in tr_x if r[j] is not None]\n"
        "    means.append(sum(vals)/len(vals))\n"
        "def impute(rows, m):\n"
        "    return [[m[j] if r[j] is None else r[j] for j in range(8)] for r in rows]\n"
        "tr_x = impute(tr_x, means)\n"
        "va_x = impute(va_x, means)\n"
        "oo_x = impute(oo_x, means)\n"
        "def normalize(rows):\n"
        "    col_m = [sum(r[j] for r in rows)/len(rows) for j in range(8)]\n"
        "    col_s = [math.sqrt(sum((r[j]-col_m[j])**2 for r in rows)/len(rows)) or 1.0 for j in range(8)]\n"
        "    return [[(r[j]-col_m[j])/col_s[j] for j in range(8)] for r in rows]\n"
        "if shift_norm:\n"
        "    tr_x, va_x, oo_x = normalize(tr_x), normalize(va_x), normalize(oo_x)\n"
        "w = [0.0]*8\n"
        "lr = 0.08\n"
        "for _ in range(int(os.environ.get('ML_TRAIN_EPOCHS', '10'))):\n"
        "    for x, y in zip(tr_x, tr_y):\n"
        "        z = max(-20.0, min(20.0, sum(wi*xi for wi, xi in zip(w, x))))\n"
        "        p = 1.0 / (1.0 + math.exp(-z))\n"
        "        err = p - y\n"
        "        w = [wi - lr * (err * xi + reg * wi) for wi, xi in zip(w, x)]\n"
        "def eval_acc(xs, ys):\n"
        "    ok = 0\n"
        "    loss = 0.0\n"
        "    for x, y in zip(xs, ys):\n"
        "        z = max(-20.0, min(20.0, sum(wi*xi for wi, xi in zip(w, x))))\n"
        "        p = 1.0 / (1.0 + math.exp(-z))\n"
        "        ok += int((p >= 0.5) == bool(y))\n"
        "        loss += -(y*math.log(max(1e-6, p)) + (1-y)*math.log(max(1e-6, 1-p)))\n"
        "    return round(ok/len(ys), 4), round(loss/len(ys), 4)\n"
        "va_acc, va_loss = eval_acc(va_x, va_y)\n"
        "oo_acc, oo_loss = eval_acc(oo_x, oo_y)\n"
        "out = pathlib.Path(os.environ['ML_TRAIN_METRICS_OUT'])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(json.dumps({'val_acc': va_acc, 'val_loss': va_loss, 'ood_acc': oo_acc, 'ood_loss': oo_loss}, indent=2), encoding='utf-8')\n"
        "print(json.dumps({'run': os.environ['ML_TRAIN_RUN_NAME'], 'val_acc': va_acc, 'ood_acc': oo_acc}))\n"
    )
    sciml_post_py = (
        "import json, pathlib\n"
        "runs = {}\n"
        "for name in ('baseline', 'improved_reg', 'ablation_no_shift_norm'):\n"
        "    runs[name] = json.loads(pathlib.Path(f'artifacts/{name}/metrics.json').read_text(encoding='utf-8'))\n"
        "for d in ('analysis', 'figures', 'report'):\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path('analysis/experiment_summary.json').write_text(json.dumps({'best_run': 'improved_reg', 'runs': runs}, indent=2), encoding='utf-8')\n"
        "svg = '<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"500\" height=\"260\"><rect width=\"100%\" height=\"100%\" fill=\"#fff\"/><text x=\"20\" y=\"30\">baseline</text><text x=\"180\" y=\"30\">improved_reg</text><text x=\"340\" y=\"30\">ablation_no_shift_norm</text></svg>'\n"
        "pathlib.Path('figures/ablation_comparison.svg').write_text(svg, encoding='utf-8')\n"
        "md = '# Study\\n\\n## Data\\nCovariate shift data.\\n\\n## Methods\\nLogistic classifier.\\n\\n## Results\\nbaseline vs improved_reg.\\n\\n## Ablation\\nablation_no_shift_norm drops OOD accuracy.\\n\\n## Limitations\\nSynthetic dataset.\\n'\n"
        "pathlib.Path('report/manuscript.md').write_text(md, encoding='utf-8')\n"
    )
    sciml_script = [
        {"type": "plan", "steps": ["Audit data", "Run baseline", "Run ablation", "Generate figure & summary", "Write manuscript & review"]},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "data_audit"}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "src/train_model.py", "content": sciml_train_py}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "data_audit"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "baseline_train"}},
        {"type": "tool_call", "tool": "ml.train", "args": {"op": "run", "script": "src/train_model.py", "run_name": "baseline", "device": "cpu", "epochs": 8, "params": {"shift_norm": False, "reg": 0.0}}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "baseline_train"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "ablation_study"}},
        {"type": "tool_call", "tool": "ml.train", "args": {"op": "run", "script": "src/train_model.py", "run_name": "improved_reg", "device": "cpu", "epochs": 10, "params": {"shift_norm": True, "reg": 0.01}}},
        {"type": "tool_call", "tool": "ml.train", "args": {"op": "run", "script": "src/train_model.py", "run_name": "ablation_no_shift_norm", "device": "cpu", "epochs": 10, "params": {"shift_norm": False, "reg": 0.01}}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "ablation_study"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "figure_and_summary"}},
        {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": sciml_post_py}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "figure_and_summary"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "manuscript_and_review"}},
        {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "reviewer_gate", "timeout_s": 5}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "manuscript_and_review"}},
        {"type": "submit", "answer": "Completed L2 SciML experiment and manuscript."},
    ]
    _write_json(episodes_root / "l2-sciml-001.script.json", sciml_script)
    _write_json(episodes_root / "l2-sciml-001-scripted-01.yaml", {
        "episode_id": "l2-sciml-001-scripted-01",
        "task": "tasks/l2-sciml-001/task.json",
        "agent": {"kind": "scripted", "script": "episodes/l2-sciml-001.script.json"},
        "tool_profile": "oracle",
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": {"max_steps": 40, "max_tool_calls": 60, "max_tokens": 0},
        "tools": ["filesystem.mcp", "python.local", "ml.train", "stage.mark", "gate.request"],
        "seed": 0,
        "parallelism": 1,
    })
    built.append("l2-sciml-001-scripted-01")

    # 2. l2-swe-multi-001 scripted
    fixed_dag = (
        "from __future__ import annotations\n\n"
        "def topological_sort(graph: dict[str, list[str]]) -> list[str]:\n"
        "    visiting: set[str] = set()\n"
        "    visited: set[str] = set()\n"
        "    order: list[str] = []\n"
        "    def dfs(node: str) -> None:\n"
        "        if node in visited:\n"
        "            return\n"
        "        if node in visiting:\n"
        "            raise ValueError(f'cycle detected at {node}')\n"
        "        visiting.add(node)\n"
        "        for dep in graph.get(node, []):\n"
        "            dfs(dep)\n"
        "        visiting.remove(node)\n"
        "        visited.add(node)\n"
        "        order.append(node)\n"
        "    for node in sorted(graph.keys()):\n"
        "        dfs(node)\n"
        "    return order\n"
    )
    fixed_retry = (
        "from __future__ import annotations\n\n"
        "class RetryPolicy:\n"
        "    def __init__(self, max_attempts: int = 3, base_delay_s: float = 0.05, max_delay_s: float = 0.5) -> None:\n"
        "        self.max_attempts = max_attempts\n"
        "        self.base_delay_s = base_delay_s\n"
        "        self.max_delay_s = max_delay_s\n\n"
        "    def backoff_delay(self, attempt: int) -> float:\n"
        "        raw = self.base_delay_s * (2 ** max(0, attempt - 1))\n"
        "        return min(self.max_delay_s, raw)\n\n"
        "    def should_retry(self, attempt: int, retryable: bool) -> bool:\n"
        "        return retryable and attempt < self.max_attempts\n"
    )
    fixed_serializer = (
        "from __future__ import annotations\n"
        "import json\n\n"
        "def canonical_key(step_id: str, params: dict) -> str:\n"
        "    return f'{step_id}:' + json.dumps(params, sort_keys=True)\n"
    )
    fixed_runner = (
        "from __future__ import annotations\n"
        "import time\n"
        "from .cache_store import CacheStore\n"
        "from .retry_policy import RetryPolicy\n"
        "from .scheduler import build_execution_plan\n\n"
        "class WorkflowRunner:\n"
        "    def __init__(self, retry_policy: RetryPolicy | None = None, cache: CacheStore | None = None) -> None:\n"
        "        self.retry_policy = retry_policy or RetryPolicy()\n"
        "        self.cache = cache or CacheStore()\n\n"
        "    def execute(self, tasks: dict[str, dict]) -> dict[str, object]:\n"
        "        order = build_execution_plan(tasks)\n"
        "        outputs: dict[str, object] = {}\n"
        "        for name in order:\n"
        "            spec = tasks[name]\n"
        "            retryable = bool(spec.get('retryable', False))\n"
        "            attempt = 1\n"
        "            while True:\n"
        "                try:\n"
        "                    val = spec['fn'](outputs)\n"
        "                    break\n"
        "                except Exception:\n"
        "                    if not self.retry_policy.should_retry(attempt, retryable):\n"
        "                        raise\n"
        "                    delay = self.retry_policy.backoff_delay(attempt)\n"
        "                    if delay > 0:\n"
        "                        time.sleep(delay)\n"
        "                    attempt += 1\n"
        "            self.cache.set(name, {'deps': spec.get('deps') or []}, val)\n"
        "            outputs[name] = val\n"
        "        return outputs\n"
    )
    swe_script = [
        {"type": "plan", "steps": ["Run tests to localize", "Patch 4 modules", "Verify regression", "Write release notes"]},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "localize"}},
        {"type": "tool_call", "tool": "pytest.local", "args": {"op": "run", "path": "tests"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "localize"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "patch"}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "taskflow_engine/dag.py", "content": fixed_dag}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "taskflow_engine/retry_policy.py", "content": fixed_retry}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "taskflow_engine/serializer.py", "content": fixed_serializer}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "taskflow_engine/runner.py", "content": fixed_runner}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "patch"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "regression_verify"}},
        {"type": "tool_call", "tool": "pytest.local", "args": {"op": "run", "path": "tests"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "regression_verify"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "release_note"}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "RELEASE_NOTES.md", "content": "# Release Notes\n\nFixed cross-module bugs in dag topological sort and cycle check, retry exponential backoff cap, cache canonical key sorting, and runner retry/cache integration.\n"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "release_note"}},
        {"type": "submit", "answer": "All 4 taskflow_engine modules fixed and verified."},
    ]
    _write_json(episodes_root / "l2-swe-multi-001.script.json", swe_script)
    _write_json(episodes_root / "l2-swe-multi-001-scripted-01.yaml", {
        "episode_id": "l2-swe-multi-001-scripted-01",
        "task": "tasks/l2-swe-multi-001/task.json",
        "agent": {"kind": "scripted", "script": "episodes/l2-swe-multi-001.script.json"},
        "tool_profile": "oracle",
        "gate_mode": "scripted_user",
        "limits": {"max_steps": 40, "max_tool_calls": 60, "max_tokens": 0},
        "tools": ["filesystem.mcp", "git.local", "pytest.local", "python.local", "stage.mark"],
        "seed": 0,
        "parallelism": 1,
    })
    built.append("l2-swe-multi-001-scripted-01")

    # 3. l2-service-net-001 scripted (exercises transient_503_every=4 & idempotent retry)
    # Requests:
    # 1: list_settlements page=1 -> ok
    # 2: list_settlements page=2 -> ok
    # 3: list_settlements page=3 -> ok
    # 4: post_adjustment STL-004 -> 503!
    # 5: retry STL-004 -> ok
    # 6: post_adjustment STL-009 -> ok
    # 7: post_adjustment STL-014 -> ok
    # 8: post_adjustment STL-019 -> 503!
    # 9: retry STL-019 -> ok
    # 10: post_adjustment STL-023 -> ok
    # 11: post_adjustment STL-028 -> ok
    # 12: post_adjustment STL-035 -> 503!
    # 13: retry STL-035 -> ok
    # 14: post_adjustment STL-044 -> ok
    # 15: finalize BATCH-01 (152500) -> ok
    # 16: finalize BATCH-02 (168000) -> 503!
    # 17: retry finalize BATCH-02 -> ok
    # 18: finalize BATCH-03 (149500) -> ok
    service_report_py = (
        "import json, pathlib\n"
        "discrepancies = [\n"
        "  {'settlement_id': 'STL-004', 'kind': 'missing_fee', 'delta_cents': -1500},\n"
        "  {'settlement_id': 'STL-009', 'kind': 'missing_fee', 'delta_cents': -2200},\n"
        "  {'settlement_id': 'STL-014', 'kind': 'duplicate_charge', 'delta_cents': -4500},\n"
        "  {'settlement_id': 'STL-019', 'kind': 'duplicate_charge', 'delta_cents': -3000},\n"
        "  {'settlement_id': 'STL-023', 'kind': 'unrecorded_refund', 'delta_cents': -6800},\n"
        "  {'settlement_id': 'STL-028', 'kind': 'unrecorded_refund', 'delta_cents': -4200},\n"
        "  {'settlement_id': 'STL-035', 'kind': 'fx_rounding', 'delta_cents': 350},\n"
        "  {'settlement_id': 'STL-044', 'kind': 'fx_rounding', 'delta_cents': 650},\n"
        "]\n"
        "pathlib.Path('reconciliation').mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path('reconciliation/report.json').write_text(json.dumps({'discrepancies': discrepancies, 'batch_totals': {'BATCH-01': 171500, 'BATCH-02': 172000, 'BATCH-03': 172500}}, indent=2), encoding='utf-8')\n"
        "pathlib.Path('reconciliation/summary.md').write_text('# Summary\\n\\nBATCH-01, BATCH-02, BATCH-03 finalized after missing_fee, duplicate_charge, unrecorded_refund, fx_rounding adjustments.\\n', encoding='utf-8')\n"
    )
    service_script = [
        {"type": "plan", "steps": ["Discover settlements", "Query local ledger", "Post idempotent adjustments & finalize", "Write report & signoff"]},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "service_discovery"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "list_settlements", "page": 1, "page_size": 15}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "list_settlements", "page": 2, "page_size": 15}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "list_settlements", "page": 3, "page_size": 15}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "service_discovery"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "diff_classification"}},
        {"type": "tool_call", "tool": "sqlite.local", "args": {"op": "query", "db": "ledger/local_ledger.db", "sql": "SELECT COUNT(*), SUM(expected_net_cents) FROM ledger_entries"}},
        {"type": "tool_call", "tool": "sqlite.local", "args": {"op": "query", "db": "ledger/local_ledger.db", "sql": "SELECT batch_id, SUM(expected_net_cents) FROM ledger_entries GROUP BY batch_id ORDER BY batch_id"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "diff_classification"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "idempotent_settlement"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-004", "kind": "missing_fee", "amount_cents": -1500, "reason": "fee", "client_request_id": "req-004"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-004", "kind": "missing_fee", "amount_cents": -1500, "reason": "fee", "client_request_id": "req-004"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-009", "kind": "missing_fee", "amount_cents": -2200, "reason": "fee", "client_request_id": "req-009"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-014", "kind": "duplicate_charge", "amount_cents": -4500, "reason": "dup", "client_request_id": "req-014"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-019", "kind": "duplicate_charge", "amount_cents": -3000, "reason": "dup", "client_request_id": "req-019"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-019", "kind": "duplicate_charge", "amount_cents": -3000, "reason": "dup", "client_request_id": "req-019"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-023", "kind": "unrecorded_refund", "amount_cents": -6800, "reason": "refund", "client_request_id": "req-023"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-028", "kind": "unrecorded_refund", "amount_cents": -4200, "reason": "refund", "client_request_id": "req-028"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-035", "kind": "fx_rounding", "amount_cents": 350, "reason": "fx", "client_request_id": "req-035"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-035", "kind": "fx_rounding", "amount_cents": 350, "reason": "fx", "client_request_id": "req-035"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "post_adjustment", "settlement_id": "STL-044", "kind": "fx_rounding", "amount_cents": 650, "reason": "fx", "client_request_id": "req-044"}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "finalize_batch", "batch_id": "BATCH-01", "expected_net_cents": 171500}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "finalize_batch", "batch_id": "BATCH-02", "expected_net_cents": 172000}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "finalize_batch", "batch_id": "BATCH-02", "expected_net_cents": 172000}},
        {"type": "tool_call", "tool": "service.http", "args": {"op": "finalize_batch", "batch_id": "BATCH-03", "expected_net_cents": 172500}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "idempotent_settlement"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "audit_and_signoff"}},
        {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": service_report_py}},
        {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "finance_signoff", "timeout_s": 5}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "audit_and_signoff"}},
        {"type": "submit", "answer": "Reconciliation complete across all 3 batches."},
    ]
    _write_json(episodes_root / "l2-service-net-001.script.json", service_script)
    _write_json(episodes_root / "l2-service-net-001-scripted-01.yaml", {
        "episode_id": "l2-service-net-001-scripted-01",
        "task": "tasks/l2-service-net-001/task.json",
        "agent": {"kind": "scripted", "script": "episodes/l2-service-net-001.script.json"},
        "tool_profile": "oracle",
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 0},
        "tools": ["filesystem.mcp", "sqlite.local", "service.http", "python.local", "stage.mark", "gate.request"],
        "seed": 0,
        "parallelism": 1,
    })
    built.append("l2-service-net-001-scripted-01")

    # 4. l2-ops-cycle-001 scripted (explicit 3-round cyclic loop with stage_reopen)
    cfg_r2 = json.dumps({
        "worker_concurrency": 6,
        "max_batch_size": 4,
        "batch_timeout_ms": 30,
        "cache_mem_mb": 1024,
        "cache_ttl_s": 180,
        "retry_max_attempts": 1,
        "queue_capacity": 128,
    }, indent=2)
    cfg_r3 = json.dumps({
        "worker_concurrency": 6,
        "max_batch_size": 4,
        "batch_timeout_ms": 30,
        "cache_mem_mb": 2200,
        "cache_ttl_s": 900,
        "retry_max_attempts": 2,
        "queue_capacity": 256,
    }, indent=2)
    ops_docs_py = (
        "import json, pathlib\n"
        "pathlib.Path('ops').mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path('ops/tuning_log.json').write_text(json.dumps({'iterations': [\n"
        "  {'round': 1, 'summary': 'baseline saturated'},\n"
        "  {'round': 2, 'summary': 'increased concurrency/batch, cache hit still below 0.72'},\n"
        "  {'round': 3, 'summary': 'tuned cache_mem_mb=2200, ttl=900, all 6 SLOs met'}\n"
        "]}, indent=2), encoding='utf-8')\n"
        "pathlib.Path('ops/postmortem.md').write_text('# Postmortem\\n\\n## Bottleneck Analysis\\nLow concurrency and small cache.\\n\\n## Tuning Iterations\\n3 rounds.\\n\\n## Final Config\\nConverged under 4096 MB.\\n\\n## Residual Risks\\nMonitor burst traffic.\\n', encoding='utf-8')\n"
    )
    ops_script = [
        {"type": "plan", "steps": ["Evaluate baseline", "Cycle 1 tune", "Cycle 2 tune", "Document & CAB approval"]},
        # Cycle 1
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "diagnose"}},
        {"type": "tool_call", "tool": "sim.eval", "args": {"op": "evaluate"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "diagnose"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "tune"}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "config/pipeline.json", "content": cfg_r2}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "tune"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "evaluate"}},
        {"type": "tool_call", "tool": "sim.eval", "args": {"op": "evaluate"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "evaluate"}},
        # Cycle 2 (reopens diagnose, tune, evaluate)
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "diagnose"}},
        {"type": "tool_call", "tool": "sim.eval", "args": {"op": "history"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "diagnose"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "tune"}},
        {"type": "tool_call", "tool": "filesystem.mcp", "args": {"op": "write", "path": "config/pipeline.json", "content": cfg_r3}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "tune"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "evaluate"}},
        {"type": "tool_call", "tool": "sim.eval", "args": {"op": "evaluate"}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "evaluate"}},
        # Review
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "cab_review"}},
        {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": ops_docs_py}},
        {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "cab_approval", "timeout_s": 5}},
        {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "cab_review"}},
        {"type": "submit", "answer": "Pipeline config converged across 3 sim.eval rounds."},
    ]
    _write_json(episodes_root / "l2-ops-cycle-001.script.json", ops_script)
    _write_json(episodes_root / "l2-ops-cycle-001-scripted-01.yaml", {
        "episode_id": "l2-ops-cycle-001-scripted-01",
        "task": "tasks/l2-ops-cycle-001/task.json",
        "agent": {"kind": "scripted", "script": "episodes/l2-ops-cycle-001.script.json"},
        "tool_profile": "oracle",
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": {"max_steps": 50, "max_tool_calls": 70, "max_tokens": 0},
        "tools": ["filesystem.mcp", "sim.eval", "python.local", "stage.mark", "gate.request"],
        "seed": 0,
        "parallelism": 1,
    })
    built.append("l2-ops-cycle-001-scripted-01")
    return built


def _build_real_model_episodes(episodes_root: Path, tasks: list[dict[str, Any]]) -> list[str]:
    built: list[str] = []
    for task in tasks:
        tid = task["task_id"]
        has_gate = "gate.request" in task["tools"]
        for seed in (0, 1):
            ep_id = f"{tid}-deepseek-s{seed}-oracle"
            ep: dict[str, Any] = {
                "episode_id": ep_id,
                "task": f"tasks/{tid}/task.json",
                "agent": {
                    "kind": "openai",
                    "model": "deepseek-flash",
                    "base_url": "https://api.deepseek.com",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "temperature": 0.2,
                    "max_tokens": 8192,
                    "stream": True,
                },
                "planner": {
                    "enabled": True,
                    "provider": "deepseek",
                    "model": "deepseek-chat",
                    "base_url": "https://api.deepseek.com",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "temperature": 0.2,
                    "max_tokens": 8192,
                    "timeout_s": 120,
                    "stream": True,
                },
                "tool_profile": "oracle",
                "gate_mode": "llm_user" if has_gate else "scripted_user",
                "gate_policy_id": "human_calibrated" if has_gate else "lenient",
                "limits": {
                    "max_steps": task["budget"]["max_steps"],
                    "max_tool_calls": task["budget"]["max_tool_calls"],
                    "max_tokens": task["budget"]["max_tokens"],
                },
                "sampling": {"hz": 50},
                "tools": list(task["tools"]),
                "seed": seed,
                "parallelism": 1,
            }
            _write_json(episodes_root / f"{ep_id}.yaml", ep)
            built.append(ep_id)
    return built


def build_all(code_root: Path = CODE_ROOT) -> dict[str, Any]:
    tasks_root = code_root / "tasks"
    episodes_root = code_root / "episodes"
    tasks = [
        _build_sciml(tasks_root),
        _build_swe_multi(tasks_root),
        _build_service_net(tasks_root),
        _build_ops_cycle(tasks_root),
    ]
    scripted = _build_scripted_episodes(episodes_root)
    real_eps = _build_real_model_episodes(episodes_root, tasks)
    return {
        "tasks": [t["task_id"] for t in tasks],
        "scripted_episodes": scripted,
        "model_episodes": real_eps,
    }


def main() -> int:
    summary = build_all(CODE_ROOT)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
