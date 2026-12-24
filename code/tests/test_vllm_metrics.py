"""Unit tests for vllm_metrics sidecar and request-window alignment."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from runner.orchestrator import run_episode
from runner.vllm_metrics import (
    EngineMetricsSidecar,
    align_request_engine_metrics,
    derive_metrics_url,
    parse_vllm_metrics,
)

ROOT = Path(__file__).resolve().parents[1]


class _FakeVLLMServer:
    def __init__(self) -> None:
        self.kv_perc = 0.25
        self.queries = 100
        self.hits = 90
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def __enter__(self) -> "_FakeVLLMServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/metrics":
                    body = (
                        "# HELP vllm:kv_cache_usage_perc KV cache usage\n"
                        f"vllm:kv_cache_usage_perc {parent.kv_perc}\n"
                        "vllm:num_requests_running 1\n"
                        "vllm:num_requests_waiting 0\n"
                        f"vllm:prefix_cache_queries_total {parent.queries}\n"
                        f"vllm:prefix_cache_hits_total {parent.hits}\n"
                        "vllm:num_preemptions_total 0\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                time.sleep(0.05)
                resp = {
                    "id": "chatcmpl-test-1",
                    "model": "Qwen2.5-7B-Instruct",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "done"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 11,
                        "total_tokens": 131,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self.server is not None
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __exit__(self, *exc: object) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class VLLMMetricsTests(unittest.TestCase):
    def test_parse_vllm_metrics_supports_colon_and_underscore_names(self) -> None:
        sample = (
            "vllm:kv_cache_usage_perc{engine=\"0\"} 0.42\n"
            "vllm:num_requests_running{engine=\"0\"} 2\n"
            "vllm:num_requests_waiting{engine=\"0\"} 1\n"
            "vllm_prefix_cache_queries_total 200\n"
            "vllm_prefix_cache_hits_total 150\n"
            "vllm:num_preemptions_total 3\n"
        )
        parsed = parse_vllm_metrics(sample)
        self.assertEqual(parsed["kv_cache_usage_perc"], 0.42)
        self.assertEqual(parsed["kv_cache_metric_name"], "vllm:kv_cache_usage_perc")
        self.assertEqual(parsed["num_requests_running"], 2.0)
        self.assertEqual(parsed["num_requests_waiting"], 1.0)
        self.assertEqual(parsed["prefix_cache_queries_total"], 200.0)
        self.assertEqual(parsed["prefix_cache_hits_total"], 150.0)
        self.assertEqual(parsed["num_preemptions_total"], 3.0)

    def test_derive_metrics_url_strips_v1_suffix(self) -> None:
        self.assertEqual(
            derive_metrics_url({}, "http://127.0.0.1:8000/v1/"),
            "http://127.0.0.1:8000/metrics",
        )
        self.assertEqual(
            derive_metrics_url({"url": "http://127.0.0.1:9000/custom"}),
            "http://127.0.0.1:9000/custom",
        )

    def test_align_request_engine_metrics_computes_decode_tpot_and_window(self) -> None:
        samples = [
            {"ts_unix": 100.0, "ok": True, "kv_cache_usage_perc": 0.1, "num_requests_waiting": 0, "num_requests_running": 1},
            {"ts_unix": 100.2, "ok": True, "kv_cache_usage_perc": 0.35, "num_requests_waiting": 2, "num_requests_running": 3},
        ]
        aligned = align_request_engine_metrics(
            samples, 100.05, 100.3, latency_ms=250.0, ttft_ms=50.0, completion_tokens=21,
        )
        self.assertEqual(aligned["decode_ms"], 200.0)
        self.assertEqual(aligned["tpot_ms"], 10.0)
        self.assertEqual(aligned["engine_samples"], 1)
        self.assertEqual(aligned["engine_kv_peak_perc"], 0.35)
        self.assertEqual(aligned["engine_waiting_max"], 2)
        self.assertEqual(aligned["engine_running_max"], 3)

    def test_sidecar_and_orchestrator_end_to_end_alignment(self) -> None:
        tmp = ROOT / "tests" / "_tmp_vllm_metrics"
        shutil.rmtree(tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "initial").mkdir(parents=True)
        (tmp / "initial" / "hello.txt").write_text("hi\n", encoding="utf-8")
        task_path = tmp / "task.json"
        task_path.write_text(
            json.dumps({
                "task_id": "vllm-sidecar-test",
                "version": "1",
                "family": "test",
                "prompt": "submit done",
                "initial_state": {"source": str(tmp / "initial")},
                "tools": ["filesystem.mcp"],
                "success_check": [{"type": "file_exists", "path": "hello.txt"}],
                "budget": {"max_steps": 5, "max_tool_calls": 5, "max_tokens": 5000},
                "source": "unit-test",
                "license": "MIT",
            }),
            encoding="utf-8",
        )
        with _FakeVLLMServer() as srv:
            ep_path = tmp / "episode.yaml"
            ep_path.write_text(
                json.dumps({
                    "episode_id": "vllm-sidecar-ep-01",
                    "task": str(task_path),
                    "agent": {
                        "kind": "openai",
                        "model": "Qwen2.5-7B-Instruct",
                        "base_url": f"{srv.base_url}/v1",
                        "api_key_env": "TEST_VLLM_KEY",
                        "stream": False,
                    },
                    "tools": ["filesystem.mcp"],
                    "tool_profile": "oracle",
                    "gate_mode": "auto",
                    "limits": {"max_steps": 5, "max_tool_calls": 5, "max_tokens": 5000},
                    "engine_metrics": {"enabled": True, "interval_ms": 30},
                }),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_VLLM_KEY": "EMPTY"}):
                result = run_episode(ep_path, runs_dir=tmp / "runs", force=True)
        self.assertEqual(result["eval"]["status"], "pass")
        run_dir = Path(result["run_dir"])
        self.assertTrue((run_dir / "engine_metrics.jsonl").is_file())
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["engine_metrics"]["enabled"])
        self.assertGreaterEqual(meta["engine_metrics"]["ok_samples"], 2)
        reqs = json.loads((run_dir / "requests.json").read_text(encoding="utf-8"))
        self.assertEqual(reqs["request_count"], 1)
        row = reqs["requests"][0]
        self.assertGreaterEqual(row["engine_samples"], 1)
        self.assertEqual(row["engine_kv_peak_perc"], 0.25)


if __name__ == "__main__":
    unittest.main()
