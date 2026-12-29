"""Gate user simulators: auto, scripted_user, llm_user and human helpers.

The simulator only decides what a reviewer would answer.  It never edits the
workspace, never consumes model tokens (except llm_user), and always marks
decisions as simulated so policy waits are not reported as human waits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, TypeGuard

GATE_MODES = ("auto", "scripted_user", "llm_user", "human")
ARTIFACT_CHECK_TYPES = (
    "file_equals",
    "file_sha256",
    "json_equals",
    "file_exists",
    "contains",
    "sql_assert",
)

# Built-in deterministic policies used by scripted_user and as the checklist
# shell for llm_user.  All fields named in the design are explicit here.
GATE_POLICIES: dict[str, dict[str, Any]] = {
    "lenient": {
        "version": "1",
        "approve_if": {"checks": "all"},
        "reject_prob": 0.0,
        "delay_ms": 0,
        "max_revisions": 1,
        "feedback_style": "terse",
        "seed": 0,
    },
    "strict": {
        "version": "1",
        "approve_if": {
            "checks": "all",
            "stages": ["data_check", "analysis", "figure", "report"],
        },
        "reject_prob": 0.0,
        "delay_ms": 50,
        "max_revisions": 2,
        "feedback_style": "checklist",
        "seed": 0,
    },
    "random": {
        "version": "1",
        "approve_if": {"checks": "all"},
        "reject_prob": 0.5,
        "delay_ms": {
            "distribution": "lognormal",
            "median_ms": 80,
            "sigma": 0.4,
            "min_ms": 0,
            "max_ms": 400,
        },
        "max_revisions": 2,
        "feedback_style": "random_note",
        "seed": 0,
    },
    # Empirical wait distribution and first-gate rejection rate measured from
    # the S6.5 human gate matrix (12 runs, 23 decisions, 2026-12-17).  The
    # reviewer always sees the task artifacts; stochastic rejection is the
    # calibrated reviewer discretion component.
    "human_calibrated": {
        "version": "1",
        "approve_if": {"checks": "none"},
        "reject_prob": 0.25,
        "force_policy_decision": True,
        "delay_ms": {
            "distribution": "empirical",
            "samples_ms": [
                30337.468, 107820.406, 16567.254, 86581.353, 87081.84,
                63481.901, 33877.079, 231959.795, 4765.031, 34386.877,
                21088.65, 51199.214, 8284.944, 303371.113, 25071.77,
                84480.447, 149168.756, 49448.723, 10538.544, 20081.91,
                145063.278, 11044.397, 5780.497,
            ],
            "source": "S6.5 human_gate_log.json: 12 runs, 23 gate decisions (2026-12-17)",
            "reject_prob_source": "3/12 first-gate human rejections",
        },
        "max_revisions": 1,
        "feedback_style": "checklist",
        "seed": 0,
    },
}
POLICY_NAMES = tuple(GATE_POLICIES)


def policy_names() -> tuple[str, ...]:
    return POLICY_NAMES


def resolve_policy(policy_id: str) -> dict[str, Any]:
    """Return a defensive copy of one built-in policy."""
    if policy_id not in GATE_POLICIES:
        raise ValueError(
            f"unknown gate_policy_id: {policy_id!r}; allowed={sorted(GATE_POLICIES)}"
        )
    policy = json.loads(json.dumps(GATE_POLICIES[policy_id], ensure_ascii=False))
    validate_policy(policy, f"gate_policy({policy_id})")
    return policy


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_policy(policy: Any, where: str = "gate_policy") -> dict[str, Any]:
    if not isinstance(policy, dict):
        raise ValueError(f"{where} must be an object")
    required = (
        "version",
        "approve_if",
        "reject_prob",
        "delay_ms",
        "max_revisions",
        "feedback_style",
        "seed",
    )
    for key in required:
        if key not in policy:
            raise ValueError(f"{where}.{key} is required")
    if not isinstance(policy["version"], str) or not policy["version"].strip():
        raise ValueError(f"{where}.version must be a non-empty string")
    approve_if = policy["approve_if"]
    if not isinstance(approve_if, dict):
        raise ValueError(f"{where}.approve_if must be an object")
    unknown = set(approve_if) - {"checks", "stages"}
    if unknown:
        raise ValueError(f"{where}.approve_if has unknown keys: {sorted(unknown)}")
    for key in ("checks", "stages"):
        value = approve_if.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value in {"all", "none"}:
            continue
        if isinstance(value, list) and all(
            isinstance(item, str) and item.strip() for item in value
        ):
            continue
        raise ValueError(
            f"{where}.approve_if.{key} must be all/none or a list of non-empty strings"
        )
    reject_prob = policy["reject_prob"]
    if not _is_number(reject_prob) or not 0.0 <= float(reject_prob) <= 1.0:
        raise ValueError(f"{where}.reject_prob must be in [0, 1]")
    delay = policy["delay_ms"]
    if _is_number(delay):
        if float(delay) < 0:
            raise ValueError(f"{where}.delay_ms must be non-negative")
    elif isinstance(delay, dict):
        distribution = delay.get("distribution", "fixed")
        if distribution == "fixed":
            if not _is_number(delay.get("ms")) or float(delay["ms"]) < 0:
                raise ValueError(f"{where}.delay_ms.ms must be non-negative")
        elif distribution == "lognormal":
            for key in ("median_ms", "sigma"):
                if not _is_number(delay.get(key)):
                    raise ValueError(f"{where}.delay_ms.{key} must be a number")
            if float(delay["median_ms"]) < 0 or float(delay["sigma"]) < 0:
                raise ValueError(f"{where}.delay_ms median_ms/sigma must be non-negative")
            for key in ("min_ms", "max_ms"):
                if key in delay and not _is_number(delay[key]):
                    raise ValueError(f"{where}.delay_ms.{key} must be a number")
            if "min_ms" in delay and "max_ms" in delay and float(delay["min_ms"]) > float(delay["max_ms"]):
                raise ValueError(f"{where}.delay_ms min_ms cannot exceed max_ms")
        elif distribution == "empirical":
            samples = delay.get("samples_ms")
            if not isinstance(samples, list) or not samples:
                raise ValueError(f"{where}.delay_ms.samples_ms must be a non-empty list")
            for index, value in enumerate(samples):
                if not _is_number(value) or float(value) < 0:
                    raise ValueError(
                        f"{where}.delay_ms.samples_ms[{index}] must be a non-negative number"
                    )
            if "source" in delay and not isinstance(delay["source"], str):
                raise ValueError(f"{where}.delay_ms.source must be a string")
        else:
            raise ValueError(f"{where}.delay_ms.distribution must be fixed, lognormal or empirical")
    else:
        raise ValueError(f"{where}.delay_ms must be a number or an object")
    revisions = policy["max_revisions"]
    if not isinstance(revisions, int) or isinstance(revisions, bool) or revisions < 0:
        raise ValueError(f"{where}.max_revisions must be a non-negative integer")
    if not isinstance(policy["feedback_style"], str) or not policy["feedback_style"].strip():
        raise ValueError(f"{where}.feedback_style must be a non-empty string")
    if not isinstance(policy["seed"], int) or isinstance(policy["seed"], bool):
        raise ValueError(f"{where}.seed must be an integer")
    return policy


def sample_delay_ms(spec: Any, rng: random.Random) -> float:
    """Deterministic delay sample from the policy delay specification."""
    if _is_number(spec):
        return round(float(spec), 3)
    if isinstance(spec, dict):
        distribution = spec.get("distribution", "fixed")
        if distribution == "fixed":
            return round(float(spec.get("ms", 0)), 3)
        if distribution == "lognormal":
            median = float(spec.get("median_ms", 0))
            sigma = float(spec.get("sigma", 0.0))
            # Box-Muller with explicit uniforms so the draw is stable.
            u1 = max(rng.random(), 1e-12)
            u2 = rng.random()
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            value = median * math.exp(sigma * z)
            value = max(float(spec.get("min_ms", 0.0)), value)
            if "max_ms" in spec:
                value = min(float(spec["max_ms"]), value)
            return round(value, 3)
        if distribution == "empirical":
            samples = spec.get("samples_ms") or []
            if not samples:
                return 0.0
            index = min(len(samples) - 1, int(rng.random() * len(samples)))
            return round(float(samples[index]), 3)
    return 0.0


def _rng(policy_seed: int, run_seed: int, gate_id: str, request_index: int) -> random.Random:
    material = f"{policy_seed}|{run_seed}|{gate_id}|{request_index}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _read_trace(trace_path: Path | None) -> list[dict[str, Any]]:
    if trace_path is None or not Path(trace_path).is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in Path(trace_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def evaluate_approve_if(
    approve_if: dict[str, Any],
    checks: list[dict[str, Any]],
    workspace: Path,
    trace_path: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate the reviewer policy against the current workspace/trace.

    Artifact checks are the declarative success_check entries that only read
    workspace files/SQL; trace_assert, http_state, pytest and python are excluded
    because they cannot be judged before the gate decision exists or are not
    cheap reviewer probes.
    """
    workspace = Path(workspace)
    checks_spec = approve_if.get("checks", "none")
    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    artifact_checks = [
        check for check in (checks or [])
        if isinstance(check, dict) and check.get("type") in ARTIFACT_CHECK_TYPES
    ]
    if checks_spec == "none" or checks_spec is None:
        pass
    elif checks_spec == "all":
        selected = artifact_checks
    elif isinstance(checks_spec, list):
        by_name = {str(check.get("name") or check.get("path") or "") : check for check in artifact_checks}
        for name in checks_spec:
            if name in by_name:
                selected.append(by_name[name])
            else:
                missing.append(str(name))
    else:
        missing.append(f"bad checks spec: {checks_spec!r}")
    failed_checks: list[str] = []
    check_status = "skipped"
    check_total = len(selected)
    if selected:
        from .eval import Evaluator
        result = Evaluator(selected, workspace).run()
        check_status = result.get("status", "error")
        failed_checks = [
            str(item.get("name")) for item in result.get("checks", [])
            if not item.get("passed")
        ]
        ok_checks = check_status == "pass" and not missing
    else:
        ok_checks = not missing
    checks_ok = ok_checks and not failed_checks

    stages_spec = approve_if.get("stages", "none")
    events = _read_trace(trace_path)
    started = {
        str(event.get("stage")) for event in events
        if event.get("type") == "stage_start" and event.get("stage")
    }
    ended = {
        str(event.get("stage")) for event in events
        if event.get("type") == "stage_end" and event.get("stage")
    }
    missing_stages: list[str] = []
    if stages_spec == "none" or stages_spec is None:
        ok_stages = True
    elif stages_spec == "all":
        missing_stages = sorted(started - ended)
        ok_stages = bool(ended) and not missing_stages
    elif isinstance(stages_spec, list):
        missing_stages = sorted(set(stages_spec) - ended)
        ok_stages = not missing_stages
    else:
        missing_stages = [f"bad stages spec: {stages_spec!r}"]
        ok_stages = False
    detail = {
        "checks_status": check_status,
        "checks_total": check_total,
        "failed_checks": failed_checks,
        "missing_checks": missing,
        "missing_stages": missing_stages,
        "ended_stages": sorted(ended),
    }
    return bool(checks_ok and ok_stages), detail


def _feedback(style: str, decision: str, reject_reason: str | None, detail: dict[str, Any]) -> str:
    failed = list(detail.get("failed_checks") or [])
    missing_stages = list(detail.get("missing_stages") or [])
    if decision != "reject":
        return "" if style == "terse" else "approved"
    if style == "checklist":
        parts = []
        if failed:
            parts.append("failed checks: " + ", ".join(failed[:8]))
        if missing_stages:
            parts.append("missing stages: " + ", ".join(missing_stages))
        if not parts:
            parts.append(reject_reason or "rejected")
        return "; ".join(parts)
    if style == "random_note":
        return (reject_reason or "rejected") + ": please revise before resubmitting"
    return reject_reason or "rejected"


def _reject_reason_from_detail(detail: dict[str, Any]) -> str:
    if detail.get("failed_checks"):
        return "approve_if_checks_failed"
    if detail.get("missing_checks"):
        return "approve_if_checks_missing"
    if detail.get("missing_stages"):
        return "approve_if_stages_missing"
    return "approve_if_failed"


class ScriptedUser:
    """Deterministic policy reviewer used by gate_mode=scripted_user."""

    def __init__(
        self,
        policy: dict[str, Any],
        checks: list[dict[str, Any]],
        workspace: str | Path,
        trace_path: str | Path | None = None,
        run_seed: int = 0,
        policy_id: str = "",
    ) -> None:
        self.policy = validate_policy(json.loads(json.dumps(policy)))
        self.policy_id = policy_id
        self.checks = checks or []
        self.workspace = Path(workspace)
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.run_seed = int(run_seed)
        self._requests: dict[str, int] = {}
        self._rejects: dict[str, int] = {}

    def decide(self, gate_id: str, reason: str = "") -> dict[str, Any]:
        started = time.perf_counter()
        request_index = self._requests.get(gate_id, 0)
        prior_rejects = self._rejects.get(gate_id, 0)
        rng = _rng(int(self.policy["seed"]), self.run_seed, gate_id, request_index)
        planned_delay = sample_delay_ms(self.policy["delay_ms"], rng)
        if planned_delay > 0:
            time.sleep(planned_delay / 1000.0)
        approve_ok, detail = evaluate_approve_if(
            self.policy["approve_if"], self.checks, self.workspace, self.trace_path,
        )
        max_revisions = int(self.policy["max_revisions"])
        reject_reason: str | None = None
        note = ""
        if not approve_ok:
            decision = "reject"
            reject_reason = _reject_reason_from_detail(detail)
        elif prior_rejects >= max_revisions:
            decision = "approve"
            note = "max_revisions_reached"
        else:
            roll = rng.random()
            if roll < float(self.policy["reject_prob"]):
                decision = "reject"
                reject_reason = "stochastic_reject"
            else:
                decision = "approve"
        note = note or _feedback(str(self.policy["feedback_style"]), decision, reject_reason, detail)
        if decision == "reject":
            self._rejects[gate_id] = prior_rejects + 1
        self._requests[gate_id] = request_index + 1
        revision_count = self._rejects.get(gate_id, 0)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "decision": decision,
            "gate_id": gate_id,
            "reason": reason,
            "by": "scripted_user",
            "note": note,
            "wait_ms": elapsed_ms,
            "planned_delay_ms": planned_delay,
            "timed_out": False,
            "gate_mode": "scripted_user",
            "gate_actor": "simulator",
            "gate_policy_id": self.policy_id,
            "gate_policy_version": self.policy["version"],
            "gate_simulated": True,
            "gate_reject_reason": reject_reason,
            "revision_count_after_reject": revision_count,
            "request_index": request_index,
            "approve_if_ok": approve_ok,
            "approve_if_detail": detail,
        }


class LLMUser:
    """LLM-backed reviewer (optional small-sample comparison).

    The raw request and response are persisted under workspace/gates so a later
    audit can verify prompt_sha256 and the returned decision.
    """

    SYSTEM = (
        "You are a strict but fair PI reviewer for a computational research task. "
        "Decide whether the submitted work may pass the gate. Reply ONLY with a JSON "
        "object: {\"decision\": \"approve\" or \"reject\", \"note\": \"...\"}. "
        "If the context contains a non-null forced_decision, you MUST return that "
        "decision and give a concrete, actionable note for the agent."
    )

    def __init__(
        self,
        policy: dict[str, Any],
        checks: list[dict[str, Any]],
        workspace: str | Path,
        trace_path: str | Path | None = None,
        run_seed: int = 0,
        policy_id: str = "",
        task_prompt: str = "",
        llm_config: dict[str, Any] | None = None,
    ) -> None:
        self.policy = validate_policy(json.loads(json.dumps(policy)))
        self.policy_id = policy_id
        self.checks = checks or []
        self.workspace = Path(workspace)
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.run_seed = int(run_seed)
        self.task_prompt = task_prompt
        self._requests: dict[str, int] = {}
        self._rejects: dict[str, int] = {}
        cfg = llm_config or {}
        self.model = str(cfg.get("model") or policy.get("model") or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
        self.base_url = str(cfg.get("base_url") or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.api_key_env = str(cfg.get("api_key_env") or "DEEPSEEK_API_KEY")
        self.temperature = float(cfg.get("temperature", policy.get("temperature", 0.0)))
        self.max_tokens = int(cfg.get("max_tokens", 256))
        self.last_prompt_sha256: str | None = None

    def _chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        payload = json.dumps(body).encode("utf-8")
        from .agent import rate_limit_delay

        rl_attempts = 0
        while True:
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    raw = response.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and rl_attempts < 12:
                    time.sleep(rate_limit_delay(exc, rl_attempts))
                    rl_attempts += 1
                    continue
                raise
        return json.loads(raw)

    def _artifact_previews(self, max_files: int = 6, max_chars: int = 1200) -> list[dict[str, Any]]:
        from .human_gate import review_artifacts

        previews: list[dict[str, Any]] = []
        paths = review_artifacts(self.workspace)
        if not paths:
            report_dir = self.workspace / "report"
            if report_dir.is_dir():
                paths = sorted(p for p in report_dir.rglob("*") if p.is_file())
        for path in paths[:max_files]:
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            text = raw[:max_chars].decode("utf-8", errors="replace")
            previews.append({
                "path": str(path.relative_to(self.workspace)).replace("\\", "/"),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "truncated": len(raw) > max_chars,
                "preview": text,
            })
        return previews

    def _messages(
        self,
        gate_id: str,
        reason: str,
        approve_ok: bool,
        detail: dict[str, Any],
        forced_decision: str | None = None,
    ) -> list[dict[str, Any]]:
        context = {
            "gate_id": gate_id,
            "reason": reason,
            "task_prompt": self.task_prompt[:4000],
            "artifact_checks_ok": approve_ok,
            "artifact_detail": detail,
            "artifacts": self._artifact_previews(),
            "forced_decision": forced_decision,
            "policy": {
                "approve_if": self.policy["approve_if"],
                "reject_prob": self.policy["reject_prob"],
                "feedback_style": self.policy["feedback_style"],
            },
        }
        return [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, sort_keys=True)},
        ]

    def decide(self, gate_id: str, reason: str = "") -> dict[str, Any]:
        started = time.perf_counter()
        request_index = self._requests.get(gate_id, 0)
        prior_rejects = self._rejects.get(gate_id, 0)
        rng = _rng(int(self.policy["seed"]), self.run_seed, gate_id, request_index)
        planned_delay = sample_delay_ms(self.policy["delay_ms"], rng)
        if planned_delay > 0:
            time.sleep(planned_delay / 1000.0)
        approve_ok, detail = evaluate_approve_if(
            self.policy["approve_if"], self.checks, self.workspace, self.trace_path,
        )
        max_revisions = int(self.policy["max_revisions"])
        forced_decision: str | None = None
        reject_reason: str | None = None
        if approve_ok and prior_rejects >= max_revisions:
            decision = "approve"
            note = "max_revisions_reached"
            raw_content = ""
            response_data: dict[str, Any] = {}
            prompt_sha = ""
        else:
            if not approve_ok:
                forced_decision = "reject"
                reject_reason = _reject_reason_from_detail(detail)
            elif rng.random() < float(self.policy["reject_prob"]):
                forced_decision = "reject"
                reject_reason = "stochastic_reject"
            elif self.policy.get("force_policy_decision"):
                forced_decision = "approve"
            messages = self._messages(gate_id, reason, approve_ok, detail, forced_decision)
            prompt_blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            prompt_sha = hashlib.sha256(prompt_blob.encode("utf-8")).hexdigest()
            self.last_prompt_sha256 = prompt_sha
            response_data = self._chat(messages)
            try:
                raw_content = str(response_data["choices"][0]["message"].get("content") or "")
            except (KeyError, IndexError, TypeError):
                raw_content = ""
            parsed = _parse_llm_decision(raw_content)
            if parsed is None:
                if forced_decision == "approve":
                    decision = "approve"
                    reject_reason = None
                    note = "approved"
                else:
                    decision = "reject"
                    reject_reason = reject_reason or "llm_unparseable_response"
                    note = "could not parse reviewer response"
            elif forced_decision == "reject":
                decision = "reject"
                note = parsed.get("note") or _feedback(
                    self.policy["feedback_style"], "reject", reject_reason or "reject", detail,
                )
            elif forced_decision == "approve":
                decision = "approve"
                note = parsed.get("note") or "approved"
            else:
                decision = parsed["decision"]
                note = parsed.get("note") or ""
                reject_reason = "llm_reject" if decision == "reject" else None
            if decision == "reject":
                self._rejects[gate_id] = prior_rejects + 1
        if decision == "approve":
            self._rejects[gate_id] = prior_rejects
        self._requests[gate_id] = request_index + 1
        revision_count = self._rejects.get(gate_id, 0)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        record = {
            "gate_id": gate_id,
            "request_index": request_index,
            "decision": decision,
            "note": note,
            "reason": reason,
            "model": self.model,
            "temperature": self.temperature,
            "prompt_sha256": prompt_sha,
            "raw_content": raw_content,
            "usage": response_data.get("usage") if isinstance(response_data, dict) else None,
            "response_id": response_data.get("id") if isinstance(response_data, dict) else None,
            "response_model": response_data.get("model") if isinstance(response_data, dict) else None,
            "approve_if_ok": approve_ok,
            "approve_if_detail": detail,
            "forced_decision": forced_decision,
            "wait_ms": elapsed_ms,
            "planned_delay_ms": planned_delay,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        gate_dir = self.workspace / "gates"
        gate_dir.mkdir(parents=True, exist_ok=True)
        (gate_dir / f"{gate_id}.llm.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        return {
            "decision": decision,
            "gate_id": gate_id,
            "reason": reason,
            "by": "llm_user",
            "note": note,
            "wait_ms": elapsed_ms,
            "planned_delay_ms": planned_delay,
            "timed_out": False,
            "gate_mode": "llm_user",
            "gate_actor": "simulator",
            "gate_policy_id": self.policy_id,
            "gate_policy_version": self.policy["version"],
            "gate_simulated": True,
            "gate_reject_reason": reject_reason,
            "revision_count_after_reject": revision_count,
            "request_index": request_index,
            "approve_if_ok": approve_ok,
            "approve_if_detail": detail,
            "forced_decision": forced_decision,
            "prompt_sha256": prompt_sha,
            "llm_model": self.model,
            "llm_temperature": self.temperature,
        }


def _parse_llm_decision(content: str) -> dict[str, Any] | None:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    decision = str(data.get("decision") or "").strip().lower()
    if decision not in {"approve", "reject"}:
        return None
    return {"decision": decision, "note": str(data.get("note") or "")[:500]}


REWORK_GATE_DECISIONS = frozenset({"reject", "edit"})


def summarize_gate_events(
    events: list[dict[str, Any]],
    gate_mode: str | None = None,
    gate_policy_id: str | None = None,
    gate_simulated: bool | None = None,
    gate_actor: str | None = None,
) -> dict[str, Any]:
    opens = [event for event in events if event.get("type") == "human_gate_open"]
    decisions = [event for event in events if event.get("type") == "human_gate_decision"]
    first = opens[0] if opens else (decisions[0] if decisions else {})
    if gate_mode is None:
        gate_mode = first.get("gate_mode")
    if gate_policy_id is None:
        gate_policy_id = first.get("gate_policy_id")
    if gate_simulated is None:
        gate_simulated = bool(first.get("gate_simulated", False))
    if gate_actor is None:
        gate_actor = first.get("gate_actor")
    waits: list[float] = []
    compact: list[dict[str, Any]] = []
    for event in decisions:
        wait = event.get("gate_wait_ms", event.get("wait_ms"))
        if _is_number(wait):
            waits.append(float(wait))
        compact.append({
            "gate_id": event.get("gate_id"),
            "decision": event.get("decision"),
            "wait_ms": wait,
            "timed_out": bool(event.get("timed_out", False)),
            "gate_reject_reason": event.get("gate_reject_reason"),
            "revision_count_after_reject": event.get("revision_count_after_reject"),
        })
    first_rework_idx = next(
        (
            index for index, event in enumerate(events)
            if event.get("type") == "human_gate_decision"
            and event.get("decision") in REWORK_GATE_DECISIONS
        ),
        None,
    )
    rework_tokens = 0
    rework_llm_calls = 0
    rework_tool_calls = 0
    if first_rework_idx is not None:
        for event in events[first_rework_idx + 1:]:
            kind = event.get("type")
            if kind == "llm_call":
                total = event.get("total_tokens")
                if not _is_number(total):
                    prompt = event.get("prompt_tokens") or 0
                    completion = event.get("completion_tokens") or 0
                    total = int(prompt) + int(completion)
                rework_tokens += int(total or 0)
                rework_llm_calls += 1
            elif kind == "tool_call":
                rework_tool_calls += 1
    rejections = sum(1 for event in decisions if event.get("decision") == "reject")
    last = decisions[-1] if decisions else {}
    return {
        "gate_mode": gate_mode,
        "gate_policy_id": gate_policy_id,
        "gate_actor": gate_actor,
        "gate_simulated": bool(gate_simulated),
        "gate_requests": len(opens),
        "decisions": compact,
        "approvals": sum(1 for event in decisions if event.get("decision") == "approve"),
        "rejections": rejections,
        "rejection_count": rejections,
        "edits": sum(1 for event in decisions if event.get("decision") == "edit"),
        "pending": sum(1 for event in decisions if event.get("decision") in {"pending", "error", None}),
        "gate_wait_ms": round(sum(waits), 3),
        "gate_wait_ms_total": round(sum(waits), 3),
        "gate_decision": last.get("decision"),
        "gate_reject_reason": last.get("gate_reject_reason"),
        "revision_count_after_reject": last.get("revision_count_after_reject", 0),
        "rework_tokens": rework_tokens,
        "rework_llm_calls": rework_llm_calls,
        "rework_tool_calls": rework_tool_calls,
    }
