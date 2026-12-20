"""Interactive operator watcher for human gates (S6.5).

It polls a run trace for pending human_gate_open events, shows the review
artifacts, asks for approve/reject/edit, writes the decision file atomically,
and waits until the run trace records that the decision was consumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.human_gate import (
    decision_path,
    find_consumed_decision,
    pending_gate_requests,
    read_trace_events,
    review_artifacts,
    validate_operator_id,
    write_decision,
)

REVIEW_HINT = (
    "请用编辑器打开上述产物核对；审批只依据实际文件内容。"
    "也可自行查看 workspace 下其他文件。"
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def print_artifacts(workspace: Path) -> None:
    print("工作区产物：")
    paths = review_artifacts(workspace)
    if not paths:
        print("  （尚未发现 analysis/results.json、figures/*.svg、report/report.md）")
    for path in paths:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        print(f"  - {path.relative_to(workspace).as_posix()} ({size} bytes)")


def prompt_for_gate(
    event: dict[str, Any], workspace: Path
) -> tuple[str, str] | None:
    gate_id = str(event.get("gate_id") or "")
    step_id = event.get("step_id")
    timeout_s = event.get("timeout_s")
    reason = str(event.get("reason") or "").strip()
    print("=" * 72)
    print(f"[人工门待审批] gate_id={gate_id}  step_id={step_id}  timeout_s={timeout_s}")
    print(f"workspace：{workspace}")
    if reason:
        print(f"模型请求理由：{reason}")
    print_artifacts(workspace)
    print(REVIEW_HINT)
    while True:
        choice = input("决定 [a]批准 / [r]拒绝并重做 / [e]修改后重做 / [q]退出: ").strip().lower()
        if choice in {"a", "approve"}:
            decision = "approve"
            break
        if choice in {"r", "reject"}:
            decision = "reject"
            break
        if choice in {"e", "edit"}:
            decision = "edit"
            break
        if choice in {"q", "quit"}:
            print("未写决定，退出 watcher；运行中的 episode 仍在等待，可能超时返回 pending。")
            return None
        print("请输入 a、r、e 或 q。")
    if decision == "approve":
        note = input("批准备注（可留空）: ").strip()
    elif decision == "reject":
        note = input("拒绝原因（必填，会回传给模型并写入 trace）: ").strip()
        while not note:
            note = input("拒绝必须写原因，请重新输入: ").strip()
    else:
        note = input("修改要求（必填，会回传给模型并写入 trace）: ").strip()
        while not note:
            note = input("edit 必须写明要改什么，请重新输入: ").strip()
    return decision, note


def wait_for_consumption(
    trace_path: Path, decided_at: str, confirm_timeout: float
) -> dict[str, Any] | None:
    deadline = time.monotonic() + max(0.0, confirm_timeout)
    while True:
        event = find_consumed_decision(read_trace_events(trace_path), decided_at)
        if event is not None:
            return event
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def watch(
    run_dir: Path,
    approver: str,
    poll_interval: float = 0.5,
    confirm_timeout: float = 60.0,
) -> int:
    workspace = run_dir / "workspace"
    trace = run_dir / "trace.jsonl"
    interval = max(0.05, float(poll_interval))
    last_status = ""
    print(f"监视运行目录：{run_dir}")
    print(f"审批者匿名 ID：{approver}；取消并退出请按 Ctrl+C。")
    while True:
        if not run_dir.is_dir():
            status = "等待运行目录出现（先在另一个终端启动 runner.cli run）..."
            if status != last_status:
                print(status)
                last_status = status
            time.sleep(interval)
            continue
        events = read_trace_events(trace)
        pending = pending_gate_requests(events)
        if pending:
            current = pending[0]
            gate_id = str(current.get("gate_id") or "")
            try:
                path = decision_path(run_dir, gate_id)
            except ValueError as exc:
                print(f"trace 中的 gate_id 无效：{exc}")
                return 1
            if path.is_file():
                status = f"检测到待消费决定文件（{gate_id}），等待运行器读取..."
                if status != last_status:
                    print(status)
                    last_status = status
                time.sleep(interval)
                continue
            last_status = ""
            result = prompt_for_gate(current, workspace)
            if result is None:
                return 0
            decision, note = result
            try:
                payload = write_decision(run_dir, gate_id, decision, approver, note)
            except ValueError as exc:
                print(f"写入决定失败：{exc}")
                continue
            decided_at = str(payload["decided_at"])
            print(f"已写入决定：{decision} by {approver} -> {path}")
            consumed = wait_for_consumption(trace, decided_at, confirm_timeout)
            if consumed is None:
                print(
                    "警告：在确认时限内未在 trace 看到该决定被消费。"
                    "若 episode 已超时或结束，此文件不会算作有效审批；"
                    "请查看 trace/eval，必要时删除残留决定文件后重跑。"
                )
            else:
                print(
                    "已确认 trace 记录："
                    f"gate_id={consumed.get('gate_id')} "
                    f"决策={consumed.get('decision')} "
                    f"by={consumed.get('gate_decided_by')} "
                    f"request_index={consumed.get('request_index')} "
                    f"gate_source={consumed.get('gate_source')}"
                )
            continue
        finished = (run_dir / "eval.json").is_file() or any(
            event.get("type") == "episode_end" for event in events
        )
        if finished:
            gates_dir = workspace / "gates"
            leftovers = sorted(gates_dir.glob("*.json")) if gates_dir.is_dir() else []
            if leftovers:
                print("警告：workspace/gates 下仍有未消费的决定文件：")
                for path in leftovers:
                    print(f"  - {path}")
            eval_data = _read_json(run_dir / "eval.json")
            if eval_data is not None:
                print(
                    f"episode 结束：eval.status={eval_data.get('status')} "
                    f"score={eval_data.get('score')}"
                )
            else:
                print("episode 已结束（未找到 eval.json，请查看运行日志/trace）。")
            return 0
        status = "等待模型运行并打开人工门（保持本终端运行）..."
        if status != last_status:
            print(status)
            last_status = status
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="episode run directory, e.g. runs/<episode>")
    parser.add_argument("--approver", required=True, help="anonymous approver id, e.g. H1")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--confirm-timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    try:
        approver = validate_operator_id(str(args.approver))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        return watch(
            Path(args.run_dir).resolve(),
            approver,
            float(args.poll_interval),
            float(args.confirm_timeout),
        )
    except KeyboardInterrupt:
        print("已退出 watcher；运行中的 episode 若仍在等待，请自行查看 trace/eval。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
