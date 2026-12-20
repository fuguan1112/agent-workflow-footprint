"""Offline tests for the S8 replay bundle, client/stages, and report collector."""

from __future__ import annotations

import email.message
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = ROOT / "runs" / "_s8_replay_tests"
_SCRATCH_SEQ = 0


@contextmanager
def scratch(name: str = "case"):
    global _SCRATCH_SEQ
    _SCRATCH_SEQ += 1
    path = TMP_ROOT / f"{name}_{_SCRATCH_SEQ}"
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_s8_test", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prepare_s8 = load_script("prepare_s8_replay")
run_s8 = load_script("run_s8_replay")
collect_s8 = load_script("collect_s8_report")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_tools(count: int) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}",
                "description": f"fixture tool {index}",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for index in range(count)
    ]


def write_probe(path: Path) -> None:
    tasks = ("l1-penguins-001", "l1-iris-001", "l1-swe-001", "l1-swe-002")
    profile_counts = {"oracle": 4, "pool20": 20, "pool40": 40}
    groups: list[dict[str, Any]] = []
    for task_id in tasks:
        for profile in ("oracle", "pool20", "pool40"):
            tools = make_tools(profile_counts[profile])
            schema_json = json.dumps(tools, ensure_ascii=False)
            messages = [{"role": "user", "content": f"probe {task_id} {profile}"}]
            groups.append(
                {
                    "group_id": f"{task_id}-{profile}",
                    "task_id": task_id,
                    "profile": profile,
                    "tools_count": profile_counts[profile],
                    "schema_chars": len(schema_json),
                    "schema_tokens_est": round(len(schema_json) / 4.0, 2),
                    "messages": messages,
                    "messages_sha256": prepare_s8.json_sha256(messages),
                    "tool_schema_json": schema_json,
                    "tool_schema_sha256": sha256_text(schema_json),
                }
            )
    write_json(
        path,
        {
            "generated_at": "2026-12-14T13:42:38Z",
            "model": "deepseek-flash",
            "schema_max_tokens": 32,
            "groups": groups,
        },
    )


def write_synthetic_runs(runs_dir: Path) -> None:
    all_ids = list(prepare_s8.SELECTED_RUN_IDS)
    counts = [19] * len(all_ids)
    extra = prepare_s8.EXPECTED_LLM_CALLS - sum(counts)
    for index in range(extra):
        counts[index] += 1
    fail_ids = {
        "l1-gapminder-001-pilot-s0-pool20",
        "l1-wine-001-pilot-s1-oracle",
    }
    error_ids = {
        "l1-iris-001-pilot-s1-oracle",
        "l1-wine-001-pilot-s1-pool20",
    }
    schema = make_tools(1)
    schema_json = json.dumps(schema, ensure_ascii=False)
    schema_sha = sha256_text(schema_json)
    base = datetime(2026, 12, 15, 16, 0, 0, tzinfo=timezone.utc)
    for run_id, call_count in zip(all_ids, counts):
        if run_id in error_ids:
            status = "error"
        elif run_id in fail_ids:
            status = "fail"
        else:
            status = "pass"
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "eval.json", {"status": status})
        events: list[dict[str, Any]] = [
            {
                "type": "episode_start",
                "tool_schema_json": schema_json,
                "tool_schema_sha256": schema_sha,
                "tools_count": 1,
            }
        ]
        for seq in range(call_count):
            tools_count = 0 if seq == 0 else 1
            messages = [
                {
                    "role": "user",
                    "content": f"{run_id} seq={seq} " + "x" * 8,
                }
            ]
            ts = (base + timedelta(seconds=15 * seq)).strftime("%Y-%m-%dT%H:%M:%S+0000")
            events.append(
                {
                    "type": "llm_call",
                    "phase": "plan" if tools_count == 0 else "exec",
                    "seq": seq,
                    "step_id": seq,
                    "ts": ts,
                    "messages": messages,
                    "messages_sha256": prepare_s8.json_sha256(messages),
                    "tools_count": tools_count,
                    "schema_chars": 0 if tools_count == 0 else len(schema_json),
                    "prompt_tokens": 100 + seq,
                }
            )
        events.append({"type": "episode_end"})
        write_jsonl(run_dir / "trace.jsonl", events)


_FULL: dict[str, Any] = {}


def full_fixture_root() -> dict[str, Any]:
    if _FULL:
        return _FULL
    base = TMP_ROOT / "full_fixture"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    runs = base / "runs"
    probe = base / "probe.json"
    bundle_dir = base / "bundle"
    write_synthetic_runs(runs)
    write_probe(probe)
    manifest = prepare_s8.prepare_bundle(runs, probe, bundle_dir)
    _FULL.update(
        {
            "base": base,
            "runs": runs,
            "probe": probe,
            "bundle_dir": bundle_dir,
            "manifest": manifest,
        }
    )
    return _FULL


class PrepareBundleTest(unittest.TestCase):
    def test_prepare_bundle_selects_24_runs_and_465_calls(self) -> None:
        fx = full_fixture_root()
        manifest = fx["manifest"]
        self.assertTrue(manifest["complete"], manifest["errors"])
        self.assertEqual(manifest["errors"], [])
        self.assertEqual(manifest["selected_runs"], 24)
        self.assertEqual(manifest["swe"], 12)
        self.assertEqual(manifest["science"], 12)
        self.assertEqual(manifest["status_counts"], {"pass": 20, "fail": 2, "error": 2})
        self.assertEqual(manifest["llm_calls"], 465)
        self.assertEqual(manifest["groups"], 12)
        self.assertEqual(manifest["real_pace_runs"], 4)
        self.assertEqual(manifest["selected_run_ids"], list(prepare_s8.SELECTED_RUN_IDS))
        self.assertEqual(manifest["real_pace_run_ids"], list(prepare_s8.REAL_PACE_RUN_IDS))

        bundle_dir = fx["bundle_dir"]
        traces = [
            json.loads(line)
            for line in (bundle_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        groups = [
            json.loads(line)
            for line in (bundle_dir / "groups.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(traces), 24)
        self.assertEqual(sum(t["category"] == "swe" for t in traces), 12)
        self.assertEqual(sum(t["category"] == "science" for t in traces), 12)
        self.assertEqual(sum(t["eval_status"] == "pass" for t in traces), 20)
        self.assertEqual(sum(t["eval_status"] == "fail" for t in traces), 2)
        self.assertEqual(sum(t["eval_status"] == "error" for t in traces), 2)
        self.assertEqual(sum(len(t["calls"]) for t in traces), 465)
        self.assertEqual(len(groups), 12)
        self.assertTrue(all(g["warm_repeats"] == 3 for g in groups))
        self.assertEqual(
            sorted(g["group_id"] for g in groups),
            sorted(f"{task}-{profile}" for task in ("l1-penguins-001", "l1-iris-001", "l1-swe-001", "l1-swe-002") for profile in ("oracle", "pool20", "pool40")),
        )
        for trace in traces:
            schema = json.loads(trace["tool_schema_json"])
            self.assertEqual(trace["tool_schema_sha256"], sha256_text(trace["tool_schema_json"]))
            self.assertEqual(len(schema), trace["tools_count"])
            for call in trace["calls"]:
                self.assertEqual(call["messages_sha256"], prepare_s8.json_sha256(call["messages"]))
                if call["tools_count"] == 0:
                    self.assertIsNone(call["tools"])
                else:
                    self.assertEqual(len(call["tools"]), call["tools_count"])
                    self.assertEqual(call["tools"], schema)
        for name, info in manifest["files"].items():
            text = (bundle_dir / name).read_text(encoding="utf-8")
            self.assertEqual(info["sha256"], sha256_text(text))
            self.assertEqual(info["lines"], len(text.splitlines()))
        loaded = run_s8._load_bundle(bundle_dir)
        self.assertEqual(loaded["manifest"]["selected_runs"], 24)
        plan_calls = [c for t in loaded["traces"] for c in t["calls"] if c["tools_count"] == 0]
        exec_calls = [c for t in loaded["traces"] for c in t["calls"] if c["tools_count"] > 0]
        self.assertTrue(plan_calls)
        self.assertTrue(exec_calls)
        self.assertTrue(all(c["tools"] is None for c in plan_calls))
        self.assertTrue(all(len(c["tools"]) == c["tools_count"] for c in exec_calls))

    def test_schema_sha_mismatch_fails_build_and_removes_partial_outputs(self) -> None:
        fx = full_fixture_root()
        with scratch(self._testMethodName) as tmp:
            tmp_path = Path(tmp)
            runs = tmp_path / "runs"
            shutil.copytree(fx["runs"], runs)
            target = runs / "l1-penguins-001-pilot-s0-oracle" / "trace.jsonl"
            events = [
                json.loads(line)
                for line in target.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            events[0]["tool_schema_sha256"] = "0" * 64
            write_jsonl(target, events)
            out = tmp_path / "bundle_bad"
            manifest = prepare_s8.prepare_bundle(runs, fx["probe"], out)
            self.assertFalse(manifest["complete"])
            self.assertTrue(
                any("tool_schema_sha256 mismatch" in error for error in manifest["errors"]),
                manifest["errors"],
            )
            self.assertFalse((out / "traces.jsonl").exists())
            self.assertFalse((out / "groups.jsonl").exists())
            with self.assertRaises(run_s8.ReplayError):
                run_s8._load_bundle(out)

    def test_load_bundle_rejects_manifest_count_mismatch(self) -> None:
        fx = full_fixture_root()
        with scratch(self._testMethodName) as tmp:
            copy_dir = Path(tmp) / "bundle"
            shutil.copytree(fx["bundle_dir"], copy_dir)
            manifest_path = copy_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["llm_calls"] = manifest["llm_calls"] - 1
            write_json(manifest_path, manifest)
            with self.assertRaises(run_s8.ReplayError) as ctx:
                run_s8._load_bundle(copy_dir)
            self.assertIn("llm_call count mismatch", str(ctx.exception))


class FakeHTTPResponse:
    def __init__(self, lines: list[bytes], status: int = 200) -> None:
        self._lines = list(lines)
        self.status = status
        self.closed = False

    def readline(self) -> bytes:
        if not self._lines:
            return b""
        return self._lines.pop(0)

    def read(self) -> bytes:
        data = b"".join(self._lines)
        self._lines = []
        return data

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


class FakeOpener:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[Any] = []

    def open(self, request: Any, timeout: Any = None) -> Any:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def sse_stream(chunks: list[dict[str, Any]]) -> list[bytes]:
    lines: list[bytes] = []
    for chunk in chunks:
        lines.append(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n").encode("utf-8"))
        lines.append(b"\n")
    lines.append(b"data: [DONE]\n")
    lines.append(b"\n")
    return lines


class ReplayClientTest(unittest.TestCase):
    def test_chat_stream_records_role_only_ttft_and_usage(self) -> None:
        chunks = [
            {"id": "resp-1", "choices": [{"delta": {"role": "assistant"}}]},
            {"id": "resp-1", "choices": [{"delta": {"content": "ok"}}]},
            {
                "id": "resp-1",
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 1,
                    "total_tokens": 101,
                    "prompt_tokens_details": {"cached_tokens": 64},
                },
            },
        ]
        opener = FakeOpener([FakeHTTPResponse(sse_stream(chunks))])
        client = run_s8.ReplayClient(
            "http://stub", model="Qwen2.5-7B-Instruct", timeout_s=5.0, api_key="", opener=opener
        )
        messages = [{"role": "user", "content": "你好，回放"}]
        tools = make_tools(2)
        result = client.chat_stream(messages, tools=tools)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["http_status"], 200)
        self.assertEqual(result["ttft_scope"], "first_choice_chunk_role_only")
        self.assertTrue(result["first_chunk_role_only"])
        self.assertFalse(result["first_chunk_has_content"])
        self.assertIsNotNone(result["ttft_ms"])
        self.assertIsNotNone(result["first_token_ttft_ms"])
        self.assertEqual(result["response_id"], "resp-1")
        self.assertEqual(result["prompt_tokens"], 100)
        self.assertEqual(result["cached_tokens"], 64)
        self.assertAlmostEqual(result["prefix_hit_ratio"], 0.64)
        self.assertTrue(result["usage_received"])
        self.assertEqual(result["usage_only_chunks_ignored"], 1)
        self.assertEqual(len(opener.requests), 1)
        request = opener.requests[0]
        self.assertEqual(request.full_url, "http://stub/v1/chat/completions")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], "Qwen2.5-7B-Instruct")
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["tools"], tools)
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["temperature"], 0.0)
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})

    def test_chat_stream_without_tools_sends_no_tool_fields(self) -> None:
        chunks = [{"id": "r2", "choices": [{"delta": {"content": "ok"}}]}]
        opener = FakeOpener([FakeHTTPResponse(sse_stream(chunks))])
        client = run_s8.ReplayClient("http://stub", model="m", timeout_s=5.0, api_key="", opener=opener)
        result = client.chat_stream([{"role": "user", "content": "hi"}], tools=None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["ttft_scope"], "first_choice_chunk")
        body = json.loads(opener.requests[0].data.decode("utf-8"))
        self.assertNotIn("tools", body)
        self.assertNotIn("tool_choice", body)

    def test_context_overflow_is_recorded_without_truncating_messages(self) -> None:
        long_text = "A" * 40000
        messages = [{"role": "user", "content": long_text}]
        payload = json.dumps(
            {
                "error": {
                    "message": (
                        "This model's maximum context length is 32768 tokens. "
                        "However, your messages resulted in 40000 tokens."
                    )
                }
            }
        ).encode("utf-8")
        error = urllib.error.HTTPError(
            "http://stub/v1/chat/completions", 400, "Bad Request", email.message.Message(), io.BytesIO(payload)
        )
        opener = FakeOpener([error])
        client = run_s8.ReplayClient("http://stub", model="m", timeout_s=5.0, api_key="", opener=opener)
        result = client.chat_stream(messages)
        self.assertEqual(result["status"], "skipped_context_overflow")
        self.assertEqual(result["http_status"], 400)
        self.assertIn("maximum context length", result["error"])
        self.assertIsNone(result["ttft_ms"])
        body = json.loads(opener.requests[0].data.decode("utf-8"))
        self.assertEqual(body["messages"], messages)
        self.assertEqual(len(body["messages"][0]["content"]), 40000)

    def test_reset_prefix_cache_requires_http_200(self) -> None:
        opener_bad = FakeOpener([FakeHTTPResponse([b"not found"], status=404)])
        client_bad = run_s8.ReplayClient("http://stub", api_key="", opener=opener_bad)
        with self.assertRaises(run_s8.ReplayError):
            client_bad.reset_prefix_cache()
        self.assertEqual(opener_bad.requests[0].get_method(), "POST")
        self.assertTrue(opener_bad.requests[0].full_url.endswith("/reset_prefix_cache"))
        opener_ok = FakeOpener([FakeHTTPResponse([b"{}"], status=200)])
        client_ok = run_s8.ReplayClient("http://stub", api_key="", opener=opener_ok)
        self.assertEqual(client_ok.reset_prefix_cache(), "{}")


def ok_result(**overrides: Any) -> dict[str, Any]:
    base = {
        "status": "ok",
        "http_status": 200,
        "prompt_tokens": 100,
        "completion_tokens": 1,
        "total_tokens": 101,
        "cached_tokens": 0,
        "prefix_hit_ratio": 0.0,
        "ttft_ms": 1.0,
        "first_token_ttft_ms": 1.0,
        "latency_ms": 2.0,
        "response_id": "r1",
        "error": None,
        "first_chunk_role_only": False,
        "first_chunk_has_content": True,
        "ttft_scope": "first_choice_chunk",
        "usage_received": True,
        "usage_only_chunks_ignored": 0,
        "malformed_sse_chunks": 0,
    }
    base.update(overrides)
    return base


class FakeStageClient:
    def __init__(
        self,
        results: list[dict[str, Any]] | None = None,
        reset_error: str | None = None,
    ) -> None:
        self.base_url = "http://stub"
        self.model = "Qwen2.5-7B-Instruct"
        self.results = [dict(row) for row in (results or [])]
        self.reset_error = reset_error
        self.metrics_text = (
            "vllm:kv_cache_usage_perc 0.25\n"
            "vllm:num_requests_waiting 0\n"
            "vllm:num_requests_running 1\n"
        )
        self.reset_calls = 0
        self.chat_calls: list[dict[str, Any]] = []
        self.text_calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def clone(self) -> "FakeStageClient":
        return FakeStageClient(reset_error=self.reset_error)

    def reset_prefix_cache(self) -> str:
        with self._lock:
            self.reset_calls += 1
            if self.reset_error is not None:
                raise run_s8.ReplayError(self.reset_error)
        return "{}"

    def chat_stream(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
        max_tokens: int = 1,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            self.chat_calls.append(
                {
                    "messages": messages,
                    "tools": tools,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            )
            if self.results:
                return dict(self.results.pop(0))
        return ok_result()

    def request_text(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        timeout: float = 30.0,
    ) -> tuple[int | None, str, str | None]:
        with self._lock:
            self.text_calls.append((method, path))
        if path == "/metrics":
            return 200, self.metrics_text, None
        return 404, "", None


class FakePreflightClient(FakeStageClient):
    def __init__(self, health_status: int = 200) -> None:
        super().__init__()
        self.health_status = health_status
        self.warm_seen = 0

    def request_text(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        timeout: float = 30.0,
    ) -> tuple[int | None, str, str | None]:
        with self._lock:
            self.text_calls.append((method, path))
        if path == "/health":
            if self.health_status != 200:
                return self.health_status, "unhealthy", None
            return 200, "", None
        if path == "/v1/models":
            return 200, json.dumps({"data": [{"id": self.model, "max_model_len": 32768}]}), None
        if path == "/version":
            return 200, json.dumps({"version": "0.9.0"}), None
        return 404, "", None

    def chat_stream(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
        max_tokens: int = 1,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            self.chat_calls.append(
                {
                    "messages": messages,
                    "tools": tools,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            )
        prompt = messages[0].get("content", "") if messages else ""
        if "quick brown fox" in prompt:
            cached = 0 if self.warm_seen == 0 else 64
            self.warm_seen += 1
        else:
            cached = 0
        prompt_tokens = 100 + len(prompt)
        return ok_result(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
            prefix_hit_ratio=cached / prompt_tokens,
        )


def make_small_bundle() -> dict[str, Any]:
    schema = make_tools(1)
    schema_json = json.dumps(schema, ensure_ascii=False)
    schema_sha = sha256_text(schema_json)

    def make_call(seq: int, tools_count: int, ts: str) -> dict[str, Any]:
        messages = [{"role": "user", "content": f"msg-{seq}"}]
        return {
            "run_id": "",
            "phase": "plan" if tools_count == 0 else "exec",
            "seq": seq,
            "step_id": seq,
            "ts": ts,
            "messages": messages,
            "messages_sha256": prepare_s8.json_sha256(messages),
            "tools_count": tools_count,
            "schema_chars": 0 if tools_count == 0 else len(schema_json),
            "tools": None if tools_count == 0 else schema,
        }

    run_ids = list(prepare_s8.REAL_PACE_RUN_IDS)
    traces: list[dict[str, Any]] = []
    for index, run_id in enumerate(run_ids):
        if index == 0:
            calls = [
                make_call(0, 0, "2026-12-15T16:00:00.000Z"),
                make_call(1, 1, "2026-12-15T16:00:00.050Z"),
            ]
        else:
            calls = [make_call(0, 1, "2026-12-15T16:00:00.000Z")]
        for call in calls:
            call["run_id"] = run_id
        traces.append(
            {
                "run_id": run_id,
                "task_id": run_id.split("-pilot-")[0],
                "category": "swe" if run_id.startswith("l1-swe-") else "science",
                "trial": "s0",
                "profile": "oracle",
                "eval_status": "pass",
                "tool_schema_json": schema_json,
                "tool_schema_sha256": schema_sha,
                "tools_count": 1,
                "llm_calls": len(calls),
                "calls": calls,
            }
        )
    group_messages = [{"role": "user", "content": "group prompt"}]
    groups = [
        {
            "group_id": "g1",
            "task_id": "l1-penguins-001",
            "profile": "oracle",
            "tools_count": 1,
            "schema_chars": len(schema_json),
            "schema_tokens_est": 1.0,
            "messages": group_messages,
            "messages_sha256": prepare_s8.json_sha256(group_messages),
            "tools": schema,
            "tool_schema_json": schema_json,
            "tool_schema_sha256": schema_sha,
            "cold_requests": 1,
            "warm_repeats": 3,
        }
    ]
    manifest = {
        "complete": True,
        "errors": [],
        "selected_runs": 4,
        "llm_calls": 5,
        "groups": 1,
        "real_pace_runs": 4,
        "real_pace_run_ids": run_ids,
    }
    return {"manifest": manifest, "traces": traces, "groups": groups}


class RunPreflightTest(unittest.TestCase):
    def test_preflight_checks_health_models_tools_warm_and_records_env(self) -> None:
        client = FakePreflightClient()
        with scratch(self._testMethodName) as tmp:
            out = Path(tmp) / "preflight.json"
            result = run_s8.run_preflight(
                client,
                make_small_bundle(),
                out,
                model_revision="a" * 40,
                model_path=None,
                include_system_env=False,
            )
            self.assertTrue(result["ok"], result["errors"])
            self.assertEqual(result["errors"], [])
            for name in (
                "health",
                "models",
                "reset_prefix_cache",
                "tools_request",
                "warm_cache",
            ):
                self.assertTrue(result["checks"][name]["ok"], name)
            self.assertEqual(result["max_model_len"], 32768)
            self.assertEqual(result["max_model_len_source"], "/v1/models")
            self.assertEqual(result["environment"]["vllm_version"], "0.9.0")
            self.assertEqual(result["environment"]["model_revision"], "a" * 40)
            self.assertEqual(result["environment"]["served_models"], ["Qwen2.5-7B-Instruct"])
            self.assertEqual(client.reset_calls, 2)
            self.assertEqual(len(client.chat_calls), 3)
            self.assertEqual(client.chat_calls[0]["tools"], make_tools(1))
            for call in client.chat_calls:
                self.assertEqual(call["max_tokens"], 1)
                self.assertEqual(call["temperature"], 0.0)
            self.assertTrue(result["checks"]["warm_cache"]["ok"])
            self.assertEqual(result["checks"]["warm_cache"]["cold_cached_tokens"], 0)
            self.assertEqual(result["checks"]["warm_cache"]["warm_cached_tokens"], 64)
            self.assertTrue(out.is_file())
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(saved["ok"])

    def test_preflight_fails_when_health_fails(self) -> None:
        client = FakePreflightClient(health_status=500)
        with scratch(self._testMethodName) as tmp:
            out = Path(tmp) / "preflight.json"
            result = run_s8.run_preflight(
                client,
                make_small_bundle(),
                out,
                include_system_env=False,
            )
            self.assertFalse(result["ok"])
            self.assertFalse(result["checks"]["health"]["ok"])
            self.assertTrue(result["checks"]["models"].get("skipped"))
            self.assertEqual(client.chat_calls, [])
            self.assertTrue(any("health check failed" in error for error in result["errors"]))


class RunStagesTest(unittest.TestCase):
    def test_trace_stage_keeps_overflow_rows_and_honours_tools_and_metrics(self) -> None:
        bundle = make_small_bundle()
        results = [
            ok_result(),
            ok_result(
                status="skipped_context_overflow",
                http_status=400,
                prompt_tokens=None,
                cached_tokens=None,
                prefix_hit_ratio=None,
                ttft_ms=None,
                error="maximum context length is 32768 tokens",
            ),
            ok_result(),
            ok_result(),
            ok_result(),
        ]
        client = FakeStageClient(results=results)
        with scratch(self._testMethodName) as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "trace_results.jsonl"
            info_path = tmp_path / "trace_run_info.json"
            metrics_path = tmp_path / "trace_metrics.jsonl"
            code, info = run_s8.run_trace_stage(
                client,
                bundle,
                out,
                metrics_file=metrics_path,
                run_info_path=info_path,
                interval_s=0.01,
            )
            self.assertEqual(code, 0)
            self.assertTrue(info["accounting_ok"])
            self.assertEqual(info["expected_llm_calls"], 5)
            self.assertEqual(info["sent_requests"], 5)
            self.assertEqual(info["ok"], 4)
            self.assertEqual(info["skipped_context_overflow"], 1)
            self.assertEqual(info["error"], 0)
            self.assertEqual(info["runs_completed"], 4)
            self.assertEqual(info["reset_calls"], 4)
            self.assertGreater(info["metrics"]["samples"], 0)
            rows = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 5)
            overflow = [row for row in rows if row["status"] == "skipped_context_overflow"]
            self.assertEqual(len(overflow), 1)
            self.assertEqual(overflow[0]["run_id"], bundle["traces"][0]["run_id"])
            self.assertEqual(overflow[0]["seq"], 1)
            self.assertIn("maximum context length", overflow[0]["error"])
            for row in rows:
                self.assertIsInstance(row["started_at_unix"], float)
                self.assertIsInstance(row["ended_at_unix"], float)
            self.assertEqual(len(client.chat_calls), 5)
            self.assertIsNone(client.chat_calls[0]["tools"])
            self.assertEqual(len(client.chat_calls[1]["tools"]), 1)
            self.assertEqual(
                client.chat_calls[0]["messages"], bundle["traces"][0]["calls"][0]["messages"]
            )
            for call in client.chat_calls:
                self.assertEqual(call["max_tokens"], 1)
                self.assertEqual(call["temperature"], 0.0)
            metrics_rows = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(metrics_rows)
            self.assertTrue(any(row.get("ok") is True for row in metrics_rows))
            self.assertTrue(
                any(row.get("kv_cache_usage_perc") == 0.25 for row in metrics_rows)
            )
            self.assertTrue(info_path.is_file())

    def test_trace_stage_fails_when_reset_is_unavailable(self) -> None:
        client = FakeStageClient(reset_error="reset_prefix_cache returned HTTP 404")
        with scratch(self._testMethodName) as tmp:
            out = Path(tmp) / "trace_results.jsonl"
            code, info = run_s8.run_trace_stage(client, make_small_bundle(), out)
            self.assertEqual(code, 1)
            self.assertFalse(info["accounting_ok"])
            self.assertEqual(info["sent_requests"], 0)
            self.assertEqual(client.chat_calls, [])
            self.assertTrue(
                any("reset_prefix_cache failed" in error for error in info["fatal_errors"]),
                info["fatal_errors"],
            )
            self.assertEqual(out.read_text(encoding="utf-8"), "")

    def test_groups_stage_sends_cold_then_warm_repeats(self) -> None:
        client = FakeStageClient()
        bundle = make_small_bundle()
        with scratch(self._testMethodName) as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "group_results.jsonl"
            info_path = tmp_path / "group_run_info.json"
            code, info = run_s8.run_groups_stage(
                client,
                bundle,
                out,
                run_info_path=info_path,
                interval_s=0.01,
            )
            self.assertEqual(code, 0)
            self.assertTrue(info["accounting_ok"])
            self.assertEqual(info["expected_requests"], 4)
            self.assertEqual(info["sent_requests"], 4)
            self.assertEqual(info["groups_completed"], 1)
            self.assertEqual(info["reset_calls"], 1)
            rows = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                [row["request_kind"] for row in rows], ["cold", "warm", "warm", "warm"]
            )
            self.assertEqual([row["warm_index"] for row in rows], [None, 1, 2, 3])
            for call in client.chat_calls:
                self.assertEqual(len(call["tools"]), 1)
                self.assertEqual(call["max_tokens"], 1)
                self.assertEqual(call["temperature"], 0.0)
            self.assertEqual(len(client.chat_calls), 4)

    def test_pace_stage_runs_four_streams_with_original_offsets(self) -> None:
        client = FakeStageClient()
        bundle = make_small_bundle()
        with scratch(self._testMethodName) as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "pace_results.jsonl"
            info_path = tmp_path / "pace_run_info.json"
            worker_clients: list[FakeStageClient] = []

            def factory() -> FakeStageClient:
                worker = FakeStageClient()
                worker_clients.append(worker)
                return worker

            code, info = run_s8.run_pace_stage(
                client,
                bundle,
                out,
                run_info_path=info_path,
                interval_s=0.01,
                max_num_seqs=8,
                client_factory=factory,
            )
            self.assertEqual(code, 0, info["fatal_errors"])
            self.assertTrue(info["accounting_ok"])
            self.assertEqual(info["streams"], 4)
            self.assertEqual(info["concurrency"], 4)
            self.assertEqual(info["expected_llm_calls"], 5)
            self.assertEqual(info["sent_requests"], 5)
            self.assertEqual(info["runs_completed"], 4)
            self.assertEqual(client.reset_calls, 1)
            self.assertTrue(info["pre_stage_reset"]["ok"])
            self.assertEqual(len(worker_clients), 4)
            rows = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 5)
            self.assertEqual([row["stream_index"] for row in rows], [0, 0, 1, 2, 3])
            first_offsets = info["runs"][0]["scheduled_offsets_ms"]
            self.assertEqual(first_offsets, [0.0, 50.0])
            self.assertEqual(len(info["runs"][0]["actual_send_offsets_ms"]), 2)
            for row in rows:
                self.assertIsInstance(row["actual_send_offset_ms"], float)
                self.assertIsInstance(row["started_at_unix"], float)
                self.assertIsInstance(row["ended_at_unix"], float)


class CollectReportTest(unittest.TestCase):
    def test_missing_results_are_null_with_reasons_and_incomplete(self) -> None:
        fx = full_fixture_root()
        report = collect_s8.collect_report(fx["bundle_dir"], fx["base"] / "no_results")
        self.assertFalse(report["complete"])
        self.assertEqual(report["trace_stage"]["summary"]["expected_llm_calls"], 465)
        self.assertEqual(report["trace_stage"]["summary"]["result_requests"], 0)
        self.assertEqual(report["trace_stage"]["summary"]["missing_requests"], 465)
        self.assertFalse(report["trace_stage"]["summary"]["accounting_ok"])
        self.assertEqual(report["group_stage"]["summary"]["expected_requests"], 48)
        manifest = fx["manifest"]
        traces_by_id = {
            trace["run_id"]: trace
            for trace in (
                json.loads(line)
                for line in (fx["bundle_dir"] / "traces.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        pace_expected = sum(len(traces_by_id[rid]["calls"]) for rid in manifest["real_pace_run_ids"])
        self.assertEqual(report["pace_stage"]["summary"]["expected_requests"], pace_expected)
        self.assertIn("preflight.json", report["inputs"]["missing_result_files"])
        self.assertIn("trace_results.jsonl", report["inputs"]["missing_result_files"])
        self.assertIn("vllm_stage_a.log", report["inputs"]["missing_result_files"])
        checks = report["acceptance"]["checks"]
        self.assertTrue(checks["bundle_valid"]["ok"], checks["bundle_valid"]["issues"])
        self.assertFalse(checks["preflight_ok"]["ok"])
        self.assertFalse(checks["trace_accounting"]["ok"])
        self.assertFalse(checks["group_accounting"]["ok"])
        self.assertFalse(checks["pace_accounting"]["ok"])
        first_run = report["trace_stage"]["runs"][0]
        self.assertEqual(first_run["result_requests"], 0)
        self.assertIsNone(first_run["ttft_all_p50_ms"])
        self.assertIsNone(first_run["ttft_cold_p50_ms"])
        self.assertIsNone(first_run["kv"]["kv_peak_usage_perc"])
        self.assertEqual(first_run["kv"]["kv_peak_reason"], "trace_metrics.jsonl missing")
        self.assertIsNone(first_run["kv"]["kv_peak_tokens_est"])
        self.assertTrue(report["issues"])
        self.assertEqual(report["environment"]["completeness"]["missing"] != [], True)

    def test_partial_results_preserve_overflow_and_flag_missing_unknown(self) -> None:
        fx = full_fixture_root()
        traces = [
            json.loads(line)
            for line in (fx["bundle_dir"] / "traces.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        first_run = traces[0]
        calls = first_run["calls"]
        base_ts = 1000.0
        row1 = {
            "run_id": first_run["run_id"],
            "seq": calls[0]["seq"],
            "phase": calls[0]["phase"],
            "tools_count": 0,
            "status": "ok",
            "prompt_tokens": 100,
            "cached_tokens": 64,
            "prefix_hit_ratio": 0.64,
            "ttft_ms": 10.0,
            "latency_ms": 12.0,
            "started_at_unix": base_ts,
            "ended_at_unix": base_ts + 0.5,
            "response_id": "r1",
            "error": None,
        }
        row2 = {
            "run_id": first_run["run_id"],
            "seq": calls[1]["seq"],
            "phase": calls[1]["phase"],
            "tools_count": 1,
            "status": "skipped_context_overflow",
            "prompt_tokens": None,
            "cached_tokens": None,
            "prefix_hit_ratio": None,
            "ttft_ms": None,
            "latency_ms": 5.0,
            "started_at_unix": base_ts + 1.0,
            "ended_at_unix": base_ts + 1.1,
            "response_id": None,
            "error": "maximum context length is 32768 tokens",
        }
        row3 = {
            "run_id": "unknown-run",
            "seq": 0,
            "status": "mystery",
            "error": None,
        }
        metrics_rows = [
            {
                "ts_unix": base_ts + 0.2,
                "stage": "trace",
                "ok": True,
                "kv_cache_usage_perc": 0.25,
                "kv_cache_metric_name": "vllm:kv_cache_usage_perc",
            },
            {
                "ts_unix": base_ts + 0.4,
                "stage": "trace",
                "ok": True,
                "kv_cache_usage_perc": 0.6,
                "kv_cache_metric_name": "vllm:kv_cache_usage_perc",
            },
        ]
        with scratch(self._testMethodName) as tmp:
            results = Path(tmp) / "results"
            write_jsonl(results / "trace_results.jsonl", [row1, row2, row3])
            write_jsonl(results / "trace_metrics.jsonl", metrics_rows)
            report = collect_s8.collect_report(fx["bundle_dir"], results)
            summary = report["trace_stage"]["summary"]
            self.assertEqual(summary["result_requests"], 3)
            self.assertEqual(
                summary["status_counts"],
                {"ok": 1, "skipped_context_overflow": 1, "error": 0, "unknown": 1},
            )
            self.assertEqual(summary["missing_requests"], 462)
            self.assertEqual(summary["unexpected_run_rows"], 1)
            self.assertEqual(summary["unknown_status_count"], 1)
            self.assertEqual(len(summary["non_ok_error_missing"]), 1)
            self.assertFalse(summary["accounting_ok"])
            first_report = next(
                run for run in report["trace_stage"]["runs"]
                if run["run_id"] == first_run["run_id"]
            )
            self.assertEqual(first_report["result_requests"], 2)
            self.assertEqual(first_report["status_counts"]["ok"], 1)
            self.assertEqual(first_report["status_counts"]["skipped_context_overflow"], 1)
            self.assertEqual(first_report["missing_requests"], len(calls) - 2)
            self.assertEqual(first_report["extra_requests"], 0)
            self.assertAlmostEqual(first_report["prefix_hit_rate"], 0.64)
            self.assertEqual(first_report["ttft_all_p50_ms"], 10.0)
            non_ok = first_report["non_ok_requests"]
            self.assertEqual(len(non_ok), 1)
            self.assertEqual(non_ok[0]["seq"], calls[1]["seq"])
            self.assertEqual(non_ok[0]["status"], "skipped_context_overflow")
            self.assertIn("maximum context length", non_ok[0]["error"])
            kv = first_report["kv"]
            self.assertAlmostEqual(kv["kv_peak_usage_perc"], 0.6)
            self.assertAlmostEqual(kv["kv_peak_ratio"], 0.6)
            self.assertIsNone(kv["kv_peak_tokens_est"])
            self.assertIn("kv_cache_size_tokens missing", kv["kv_peak_reason"])
            self.assertEqual(kv["samples_in_window_ok"], 2)
            missing_run = next(
                run for run in report["trace_stage"]["runs"]
                if run["run_id"] != first_run["run_id"]
            )
            self.assertEqual(missing_run["result_requests"], 0)
            self.assertIsNone(missing_run["kv"]["kv_peak_usage_perc"])
            self.assertEqual(
                missing_run["kv"]["kv_peak_reason"],
                "no result rows for this run; cannot define a metrics window",
            )
            self.assertFalse(report["complete"])

    def test_write_report_writes_json_and_markdown(self) -> None:
        fx = full_fixture_root()
        report = collect_s8.collect_report(fx["bundle_dir"], fx["base"] / "no_results")
        with scratch(self._testMethodName) as tmp:
            json_path = Path(tmp) / "s8_replay_report.json"
            md_path = Path(tmp) / "s8_replay_report.md"
            collect_s8.write_report(report, json_path, md_path)
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], collect_s8.SCHEMA_VERSION)
            self.assertFalse(loaded["complete"])
            self.assertIn("acceptance", loaded)
            markdown = md_path.read_text(encoding="utf-8")
            self.assertIn("# S8 引擎侧回放报告", markdown)
            self.assertIn("complete: false", markdown)
            self.assertIn("trace_accounting", markdown)
            self.assertIn("bundle_valid", markdown)


VLLM_011_ARGS_A = (
    "non-default args: {'model_tag': '/root/models/Qwen2.5-7B-Instruct', 'host': '127.0.0.1', "
    "'enable_auto_tool_choice': True, 'tool_call_parser': 'hermes', "
    "'enable_prompt_tokens_details': True, 'model': '/root/models/Qwen2.5-7B-Instruct', "
    "'dtype': 'bfloat16', 'max_model_len': 32768, "
    "'served_model_name': ['Qwen2.5-7B-Instruct'], 'enable_prefix_caching': True, "
    "'max_num_seqs': 1}"
)
VLLM_VERSION_LINE = "INFO 12-20 15:00:00 [core.py:600] Initializing a V1 LLM engine (v0.11.0) with config: revision=None, tokenizer_revision=None"
KV_SIZE_LINE = "INFO 12-20 15:00:01 [worker.py:100] GPU KV cache size: 123,776 tokens"


class CollectLogParseTest(unittest.TestCase):
    def test_parse_vllm_011_dict_repr_launch_args(self) -> None:
        text = "\n".join([
            "\x1b[32m" + VLLM_VERSION_LINE + "\x1b[0m",
            VLLM_011_ARGS_A,
            KV_SIZE_LINE,
        ])
        info = collect_s8.parse_vllm_log(text, "vllm_stage_a.log")
        params = info["params"]
        self.assertEqual(params["model"], "/root/models/Qwen2.5-7B-Instruct")
        self.assertEqual(params["served_model_name"], "Qwen2.5-7B-Instruct")
        self.assertEqual(params["host"], "127.0.0.1")
        self.assertIs(params["enable_auto_tool_choice"], True)
        self.assertEqual(params["tool_call_parser"], "hermes")
        self.assertEqual(params["dtype"], "bfloat16")
        self.assertEqual(params["max_model_len"], 32768)
        self.assertEqual(params["max_num_seqs"], 1)
        self.assertIs(params["enable_prefix_caching"], True)
        self.assertIsNone(params["gpu_memory_utilization"])
        self.assertEqual(info["kv_cache_size_tokens"], 123776)
        self.assertEqual(info["kv_cache_size_values"], [123776])
        self.assertEqual(info["vllm_version"], "0.11.0")
        self.assertEqual(len(info["launch_args_lines"]), 1)

    def test_parse_vllm_equals_style_launch_args(self) -> None:
        text = (
            "INFO args=Namespace(host='127.0.0.1', port=8000, max_num_seqs=8, "
            "enable_prefix_caching=True, gpu_memory_utilization=0.9, "
            "max_num_batched_tokens=4096)\n"
        )
        info = collect_s8.parse_vllm_log(text, "vllm_stage_c.log")
        params = info["params"]
        self.assertEqual(params["host"], "127.0.0.1")
        self.assertEqual(params["port"], 8000)
        self.assertEqual(params["max_num_seqs"], 8)
        self.assertIs(params["enable_prefix_caching"], True)
        self.assertEqual(params["gpu_memory_utilization"], 0.9)
        self.assertEqual(params["max_num_batched_tokens"], 4096)

    def test_build_environment_external_revision_and_default_gpu_utilization(self) -> None:
        log_a = collect_s8.parse_vllm_log("\n".join([VLLM_VERSION_LINE, VLLM_011_ARGS_A, KV_SIZE_LINE]), "a")
        log_c = collect_s8.parse_vllm_log(
            "\n".join([
                VLLM_VERSION_LINE,
                VLLM_011_ARGS_A.replace("'max_num_seqs': 1", "'max_num_seqs': 8"),
                KV_SIZE_LINE,
            ]),
            "c",
        )
        lock_info = {"present": True, "error": None, "package_count": 100, "vllm_version": "0.11.0"}
        env = collect_s8._build_environment(
            {},
            {},
            log_a,
            log_c,
            lock_info,
            None,
            None,
            None,
            {},
            model_revision_override="a" * 40,
            model_revision_source_override="external test source",
        )
        self.assertEqual(env["model_revision"], "a" * 40)
        self.assertEqual(env["model_revision_source"], "external test source")
        self.assertFalse(env["model_revision_recorded_on_host"])
        self.assertEqual(env["vllm_version"], "0.11.0")
        self.assertEqual(env["max_num_seqs_stage_a"], 1)
        self.assertEqual(env["max_num_seqs_stage_c"], 8)
        self.assertIs(env["enable_prefix_caching_stage_a"], True)
        self.assertIs(env["enable_prefix_caching_stage_c"], True)
        self.assertEqual(env["gpu_memory_utilization"], 0.9)
        self.assertIn("vLLM 0.11.0 default 0.90", env["gpu_memory_utilization_source"])
        self.assertEqual(env["kv_cache_size_tokens"], 123776)
        self.assertEqual(env["max_model_len"], 32768)
        self.assertEqual(env["model_name"], "Qwen2.5-7B-Instruct")
        missing = env["completeness"]["missing"]
        for name in (
            "model_revision",
            "max_num_seqs_stage_a",
            "max_num_seqs_stage_c",
            "gpu_memory_utilization",
            "enable_prefix_caching_stage_a",
            "enable_prefix_caching_stage_c",
            "kv_cache_size_tokens",
            "requirements_lock",
        ):
            self.assertNotIn(name, missing)
        limitations = collect_s8._limitations(env)
        self.assertTrue(any("模型 revision 不是 GPU 主机采集记录" in item for item in limitations))
        self.assertTrue(any("external test source" in item for item in limitations))
        self.assertTrue(any("gpu_memory_utilization 来源" in item for item in limitations))

    def test_host_recorded_revision_wins_over_external_override(self) -> None:
        log_a = collect_s8.parse_vllm_log("\n".join([VLLM_VERSION_LINE, VLLM_011_ARGS_A, KV_SIZE_LINE]), "a")
        log_c = collect_s8.parse_vllm_log(
            "\n".join([VLLM_VERSION_LINE, VLLM_011_ARGS_A.replace("'max_num_seqs': 1", "'max_num_seqs': 8")]),
            "c",
        )
        preflight = {
            "environment": {
                "model_revision": "b" * 40,
                "model_revision_source": "host download output",
                "vllm_version": "0.11.0",
            }
        }
        env = collect_s8._build_environment(
            {},
            preflight,
            log_a,
            log_c,
            {"present": True, "error": None, "package_count": 1, "vllm_version": "0.11.0"},
            None,
            None,
            None,
            {},
            model_revision_override="c" * 40,
            model_revision_source_override="external override",
        )
        self.assertEqual(env["model_revision"], "b" * 40)
        self.assertEqual(env["model_revision_source"], "host download output")
        self.assertTrue(env["model_revision_recorded_on_host"])
        limitations = collect_s8._limitations(env)
        self.assertFalse(any("模型 revision 不是 GPU 主机采集记录" in item for item in limitations))

    def test_collect_report_accepts_revision_override_and_records_limitation(self) -> None:
        fx = full_fixture_root()
        report = collect_s8.collect_report(
            fx["bundle_dir"],
            fx["base"] / "no_results",
            model_revision="c" * 40,
            model_revision_source="unit test external source",
        )
        env = report["environment"]
        self.assertEqual(env["model_revision"], "c" * 40)
        self.assertEqual(env["model_revision_source"], "unit test external source")
        self.assertFalse(env["model_revision_recorded_on_host"])
        self.assertTrue(any("unit test external source" in item for item in report["limitations"]))
        self.assertNotIn("model_revision", env["completeness"]["missing"])
        self.assertFalse(report["complete"])


class OfflineAndPrivacyTest(unittest.TestCase):
    def test_prepare_and_collect_have_no_network_or_dotenv_imports(self) -> None:
        import_re = re.compile(
            r"(?m)^\s*(?:import|from)\s+(?:requests|httpx|dotenv|urllib|http\.client)\b"
        )
        for name in ("prepare_s8_replay", "collect_s8_report"):
            source = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
            self.assertIsNone(import_re.search(source), name)
            self.assertNotIn("load_dotenv", source, name)
            self.assertNotIn("DEEPSEEK", source, name)

    def test_run_script_has_no_dotenv_or_deepseek_key_reference(self) -> None:
        source = (ROOT / "scripts" / "run_s8_replay.py").read_text(encoding="utf-8")
        self.assertNotIn("load_dotenv", source)
        self.assertNotIn("dotenv", source.lower())
        self.assertNotIn("DEEPSEEK", source)
        self.assertIsNone(re.search(r"\.env\b", source))

    def test_prepare_and_collect_work_without_network(self) -> None:
        fx = full_fixture_root()
        with scratch(self._testMethodName) as tmp:
            out = Path(tmp) / "bundle"
            manifest = prepare_s8.prepare_bundle(fx["runs"], fx["probe"], out)
            self.assertTrue(manifest["complete"], manifest["errors"])
            report = collect_s8.collect_report(out, Path(tmp) / "missing_results")
            self.assertFalse(report["complete"])
            self.assertEqual(report["trace_stage"]["summary"]["expected_llm_calls"], 465)


if __name__ == "__main__":
    unittest.main()
