"""Real L2 tool adapters: ml.train, service.http, and sim.eval.

Kept in a dedicated module without importing runner.tools so build_registry()
can wire them cleanly with zero circular dependencies.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .service_registry import ServiceRegistry, terminate_process_tree, wait_port_released


def _snapshot_tree(root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"files": 0, "digest": hashlib.sha256(b"").hexdigest()[:16]}
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\t")
        digest.update(path.read_bytes())
        digest.update(b"\n")
        files += 1
    return {"files": files, "digest": digest.hexdigest()[:16]}


ML_TRAIN_MANIFEST: dict[str, Any] = {
    "name": "ml.train",
    "version": "0.1.0",
    "description": (
        "Run a controlled ML training/evaluation Python script inside the workspace "
        "(op=run/status). Selects cpu or cuda automatically and records run metrics."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["run", "status"]},
            "script": {"type": "string"},
            "run_name": {"type": "string"},
            "device": {"type": "string", "enum": ["auto", "cpu", "cuda"]},
            "epochs": {"type": "integer", "minimum": 1, "maximum": 500},
            "params": {"type": "object"},
            "metrics_out": {"type": "string"},
            "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["run", "status"],
    "required_by_op": {"run": ["script", "run_name"]},
    "resource_class": "R2",
    "state_scope": "episode_local",
    "source": "local_python_ml",
    "license": "MIT",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_compute",
}


class MlTrainAdapter:
    """Controlled ML training runner supporting CPU/GPU device selection."""

    name = "ml.train"
    _cached_cuda_available: bool | None = None

    def __init__(self, workspace: str | Path, initial_source: str | Path | None = None) -> None:
        self.manifest = dict(ML_TRAIN_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = Path(initial_source).resolve() if initial_source is not None else None
        self.runs_log = self.workspace / ".ml_train_runs.json"
        self.last_meta: dict[str, Any] = {
            "exec_mode": "local_compute",
            "network_path": "local",
        }

    def _resolve(self, rel: str) -> Path:
        raw = str(rel or "").strip()
        if not raw:
            raise ValueError("path must be non-empty")
        target = (self.workspace / raw).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError(f"path escapes workspace: {rel}")
        return target

    @classmethod
    def _detect_cuda(cls) -> bool:
        if cls._cached_cuda_available is not None:
            return cls._cached_cuda_available
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            cls._cached_cuda_available = proc.returncode == 0 and bool(proc.stdout.strip())
        except Exception:
            cls._cached_cuda_available = False
        return cls._cached_cuda_available

    def _choose_device(self, requested: str) -> str:
        if requested in {"cpu", "cuda"}:
            return requested
        override = os.environ.get("ML_TRAIN_DEFAULT_DEVICE", "").strip().lower()
        if override in {"cpu", "cuda"}:
            return override
        return "cuda" if self._detect_cuda() else "cpu"

    def _load_runs(self) -> list[dict[str, Any]]:
        if not self.runs_log.is_file():
            return []
        try:
            data = json.loads(self.runs_log.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op") or "")
        self.last_meta = {"exec_mode": "local_compute", "network_path": "local"}
        if op == "status":
            runs = self._load_runs()
            return json.dumps({"ok": True, "count": len(runs), "runs": runs}, ensure_ascii=False, sort_keys=True)
        if op != "run":
            raise ValueError(f"unknown op for ml.train: {op!r}")

        script_path = self._resolve(str(args.get("script") or ""))
        if not script_path.is_file():
            raise FileNotFoundError(f"training script not found: {args.get('script')}")
        run_name = str(args.get("run_name") or "").strip()
        if not run_name:
            raise ValueError("run_name must be non-empty")

        device_req = str(args.get("device") or "auto").strip().lower()
        device_used = self._choose_device(device_req)
        epochs = int(args.get("epochs") or 12)
        timeout_s = max(1, min(3600, int(args.get("timeout_s") or 300)))
        params = args.get("params") if isinstance(args.get("params"), dict) else {}
        metrics_rel = str(args.get("metrics_out") or f"artifacts/{run_name}/metrics.json").strip()
        metrics_path = self._resolve(metrics_rel)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["ML_TRAIN_DEVICE"] = device_used
        env["ML_TRAIN_RUN_NAME"] = run_name
        env["ML_TRAIN_EPOCHS"] = str(epochs)
        env["ML_TRAIN_METRICS_OUT"] = str(metrics_path)
        env["ML_TRAIN_PARAMS_JSON"] = json.dumps(params, ensure_ascii=False, sort_keys=True)
        prior_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(self.workspace) + (os.pathsep + prior_pp if prior_pp else "")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(self.workspace),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000, 3)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-2000:]
            raise RuntimeError(f"ml.train script failed (exit={proc.returncode}): {tail}")

        metrics: dict[str, Any] | None = None
        if metrics_path.is_file():
            try:
                loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metrics = loaded
            except (OSError, json.JSONDecodeError):
                metrics = None

        entry = {
            "run_name": run_name,
            "script": script_path.relative_to(self.workspace).as_posix(),
            "device_requested": device_req,
            "device_used": device_used,
            "epochs": epochs,
            "params": params,
            "duration_ms": duration_ms,
            "exit_code": proc.returncode,
            "metrics_path": metrics_path.relative_to(self.workspace).as_posix(),
            "metrics": metrics,
        }
        runs = self._load_runs()
        runs.append(entry)
        self.runs_log.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return json.dumps({
            **entry,
            "stdout_tail": (proc.stdout or "")[-4000:],
        }, ensure_ascii=False, sort_keys=True)

    def reset(self) -> dict[str, Any]:
        if self.runs_log.exists():
            self.runs_log.unlink()
        return {"ok": True, "name": self.name, "reset_policy": "copy_initial_state"}

    def snapshot(self) -> dict[str, Any]:
        if not self.runs_log.is_file():
            return {"files": 0, "digest": hashlib.sha256(b"").hexdigest()[:16]}
        return {"files": 1, "digest": hashlib.sha256(self.runs_log.read_bytes()).hexdigest()[:16]}

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": self.name,
            "cuda_available": self._detect_cuda(),
            "runs_recorded": len(self._load_runs()),
        }


SERVICE_HTTP_MANIFEST: dict[str, Any] = {
    "name": "service.http",
    "version": "0.1.0",
    "description": (
        "Interact with the settlement reconciliation HTTP service "
        "(op=health/list_settlements/get_settlement/post_adjustment/finalize_batch/audit_log/reset). "
        "Transient 503 responses are retryable; pass client_request_id on post_adjustment for idempotency."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {
                "type": "string",
                "enum": [
                    "health",
                    "list_settlements",
                    "get_settlement",
                    "post_adjustment",
                    "finalize_batch",
                    "audit_log",
                    "reset",
                ],
            },
            "batch_id": {"type": "string"},
            "page": {"type": "integer", "minimum": 1},
            "page_size": {"type": "integer", "minimum": 1, "maximum": 100},
            "settlement_id": {"type": "string"},
            "kind": {"type": "string"},
            "amount_cents": {"type": "integer"},
            "expected_net_cents": {"type": "integer"},
            "reason": {"type": "string"},
            "client_request_id": {"type": "string"},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": [
        "health",
        "list_settlements",
        "get_settlement",
        "post_adjustment",
        "finalize_batch",
        "audit_log",
        "reset",
    ],
    "required_by_op": {
        "get_settlement": ["settlement_id"],
        "post_adjustment": ["settlement_id", "kind", "amount_cents", "reason"],
        "finalize_batch": ["batch_id", "expected_net_cents"],
    },
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_http_service",
    "license": "CC-BY-4.0",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_http",
}


class ServiceHttpAdapter:
    """Managed local (or remote) HTTP settlement reconciliation adapter."""

    name = "service.http"

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
        options: dict[str, Any] | None = None,
        *,
        service_registry: ServiceRegistry | None = None,
    ) -> None:
        self.manifest = dict(SERVICE_HTTP_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = Path(initial_source).resolve() if initial_source is not None else None
        self.options = dict(options or {})
        self.service_registry = service_registry
        self.remote_base_url = str(self.options.get("remote_base_url") or "").strip().rstrip("/")
        self.remote_tool = bool(self.remote_base_url)
        self.auto_retry = bool(self.options.get("auto_retry", False))
        self.max_retries = int(self.options.get("max_retries", 2) or 2)
        self.remote_network_path_label = str(self.options.get("network_path") or "remote_http")
        self._private_dir = self.workspace.parent / f"_service_http_state_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self._state_file = self._private_dir / "state.json"
        self._log_path = self._private_dir / "service.log"
        self._seed_file = self._resolve_seed_file()
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._port: int | None = None
        self._log_handle: Any = None
        self._service_registered = False
        self.server_instance = ""
        self.last_meta: dict[str, Any] = {}
        atexit.register(self.close)

    def _resolve_seed_file(self) -> Path | None:
        explicit = self.options.get("seed_file")
        if explicit:
            p = Path(str(explicit))
            if p.is_file():
                return p.resolve()
        if self.initial_source is not None:
            for cand in (
                self.initial_source.parent / "service_seed.json",
                self.initial_source / "world" / "service_seed.json",
            ):
                if cand.is_file():
                    return cand.resolve()
        return None

    def _ensure(self) -> None:
        if self.remote_base_url:
            return
        with self._lock:
            if self._process is not None and self._process.poll() is None and self._port:
                return
            self._private_dir.mkdir(parents=True, exist_ok=True)
            if self._seed_file and not self._state_file.is_file():
                shutil.copy2(self._seed_file, self._state_file)
            cmd = [
                sys.executable,
                "-m",
                "runner.recon_server",
                "--state-file",
                str(self._state_file),
                "--port",
                "0",
            ]
            if self._seed_file:
                cmd.extend(["--seed-file", str(self._seed_file)])
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            code_root = str(Path(__file__).resolve().parents[1])
            prior_pp = env.get("PYTHONPATH")
            env["PYTHONPATH"] = code_root + (os.pathsep + prior_pp if prior_pp else "")
            self._log_handle = self._log_path.open("a", encoding="utf-8")
            self._process = subprocess.Popen(
                cmd,
                cwd=code_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=self._log_handle,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            port: int | None = None
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if self._process.poll() is not None:
                    raise RuntimeError("recon_server exited early")
                if self._process.stdout is not None:
                    line = self._process.stdout.readline().strip()
                    if line:
                        try:
                            port = int(json.loads(line).get("port") or 0)
                            if port > 0:
                                break
                        except json.JSONDecodeError:
                            pass
                time.sleep(0.05)
            if not port:
                self._stop()
                raise RuntimeError("recon_server failed to bind port")
            self._port = port
            self.server_instance = f"local-recon-{port}"
            if self.service_registry is not None:
                self.service_registry.register(
                    "service.http",
                    self._process.pid,
                    port=port,
                    kind="http_service",
                    command=cmd,
                )
                self._service_registered = True

    @property
    def base_url(self) -> str:
        self._ensure()
        if self.remote_base_url:
            return self.remote_base_url
        return f"http://127.0.0.1:{self._port}"

    def _stop(self) -> None:
        proc = self._process
        port = self._port
        self._process = None
        self._port = None
        stop_result: dict[str, Any] | None = None
        if proc is not None:
            stop_result = terminate_process_tree(proc.pid, timeout=5.0)
            try:
                proc.wait(timeout=1)
            except Exception:
                pass
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
        released = wait_port_released(port, timeout=5.0)
        if self._service_registered and self.service_registry is not None:
            self.service_registry.unregister(
                "service.http",
                status="stopped" if released else "stopped_port_busy",
                port_released=released,
                port_release_failed=bool(port and not released),
                stop_result=stop_result,
            )
            self._service_registered = False
        self.server_instance = ""

    def close(self) -> None:
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        with self._lock:
            self._stop()
            if self._private_dir.exists():
                shutil.rmtree(self._private_dir, ignore_errors=True)

    def _set_meta(self, attempts: list[dict[str, Any]], failure_origin: str) -> None:
        last = attempts[-1] if attempts else {}
        self.last_meta = {
            "http_status": last.get("status"),
            "network_rtt_ms": last.get("network_rtt_ms"),
            "server_processing_ms": last.get("server_processing_ms"),
            "attempt": int(last.get("attempt") or 1),
            "retry_count": max(0, len(attempts) - 1),
            "http_attempts": [dict(item) for item in attempts],
            "failure_origin": failure_origin,
            "retryable": failure_origin in {"service_injected", "network", "service"},
            "network_path": self.remote_network_path_label if self.remote_base_url else "local",
            "server_instance": self.server_instance,
            "remote_base_url": self.remote_base_url,
            "authoritative": not self.remote_tool,
            "exec_mode": "remote_http" if self.remote_base_url else "local_http",
            "remote_tool": self.remote_tool,
            "server_footprint": None,
        }

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        idempotency_key: str = "",
    ) -> tuple[int, Any]:
        self._ensure()
        url = f"{self.remote_base_url}{path}" if self.remote_base_url else f"http://127.0.0.1:{self._port}{path}"
        attempts: list[dict[str, Any]] = []
        max_attempts = 1 + (self.max_retries if self.auto_retry else 0)
        for attempt in range(1, max_attempts + 1):
            data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers = {"Accept": "application/json"}
            if data is not None:
                headers["Content-Type"] = "application/json"
            if idempotency_key:
                headers["Idempotency-Key"] = idempotency_key
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            t0 = time.perf_counter_ns()
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    status = int(resp.status)
                    raw = resp.read().decode("utf-8")
                    srv_ms = resp.headers.get("X-Processing-Time-Ms")
                rtt_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                attempts.append({
                    "attempt": attempt,
                    "status": status,
                    "network_rtt_ms": rtt_ms,
                    "server_processing_ms": float(srv_ms) if srv_ms else None,
                    "failure_origin": "",
                    "retryable": False,
                })
                self._set_meta(attempts, "")
                return status, json.loads(raw) if raw.strip() else None
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace")
                status = int(exc.code)
                srv_ms = exc.headers.get("X-Processing-Time-Ms") if exc.headers else None
                rtt_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                origin = (
                    "service_injected" if status in {429, 503}
                    else ("policy" if status in {400, 403, 404, 409} else "tool")
                )
                attempts.append({
                    "attempt": attempt,
                    "status": status,
                    "network_rtt_ms": rtt_ms,
                    "server_processing_ms": float(srv_ms) if srv_ms else None,
                    "failure_origin": origin,
                    "retryable": status in {429, 503},
                })
                if status in {429, 503} and self.auto_retry and attempt < max_attempts:
                    time.sleep(0.1 * (2 ** (attempt - 1)))
                    continue
                self._set_meta(attempts, origin)
                detail = raw.strip() or f"HTTP {status}"
                if 400 <= status < 500:
                    raise ValueError(f"service.http HTTP {status}: {detail}")
                raise RuntimeError(f"service.http HTTP {status}: {detail}")
            except urllib.error.URLError as exc:
                rtt_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
                attempts.append({
                    "attempt": attempt,
                    "status": None,
                    "network_rtt_ms": rtt_ms,
                    "server_processing_ms": None,
                    "failure_origin": "network",
                    "retryable": True,
                })
                self._set_meta(attempts, "network")
                raise RuntimeError(f"service.http request failed: {exc}") from exc
        raise RuntimeError("service.http request failed")

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op") or "")
        if op == "health":
            _, payload = self._request("GET", "/health")
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if op == "reset":
            return json.dumps(self.reset(), ensure_ascii=False, sort_keys=True)
        if op == "audit_log":
            _, payload = self._request("GET", "/audit")
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if op == "list_settlements":
            params = {
                "page": int(args.get("page") or 1),
                "page_size": int(args.get("page_size") or 15),
            }
            if args.get("batch_id"):
                params["batch_id"] = str(args["batch_id"])
            qs = urllib.parse.urlencode(params)
            _, payload = self._request("GET", f"/settlements?{qs}")
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if op == "get_settlement":
            sid = urllib.parse.quote(str(args.get("settlement_id") or ""), safe="")
            _, payload = self._request("GET", f"/settlements/{sid}")
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if op == "post_adjustment":
            idem = str(args.get("client_request_id") or args.get("idempotency_key") or "")
            body = {
                "settlement_id": str(args.get("settlement_id") or ""),
                "kind": str(args.get("kind") or ""),
                "amount_cents": int(args.get("amount_cents") or 0),
                "reason": str(args.get("reason") or ""),
            }
            _, payload = self._request("POST", "/adjustments", body, idem)
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if op == "finalize_batch":
            body = {
                "batch_id": str(args.get("batch_id") or ""),
                "expected_net_cents": int(args.get("expected_net_cents") or 0),
            }
            _, payload = self._request("POST", "/batches/finalize", body)
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)
        raise ValueError(f"unknown op for service.http: {op!r}")

    def reset(self) -> dict[str, Any]:
        if self.remote_base_url:
            self._request("POST", "/reset")
            return {"ok": True, "name": self.name, "reset_policy": "remote_endpoint_reset"}
        with self._lock:
            self._stop()
            if self._state_file.is_file():
                self._state_file.unlink()
            if self._seed_file:
                self._private_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self._seed_file, self._state_file)
            return {"ok": True, "name": self.name, "reset_policy": "copy_initial_state"}

    def snapshot(self) -> dict[str, Any]:
        return _snapshot_tree(self._private_dir)

    def health(self) -> dict[str, Any]:
        try:
            _, payload = self._request("GET", "/health")
            return {"ok": True, "name": self.name, "port": self._port, **(payload or {})}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "name": self.name, "error": str(exc)}


DEFAULT_SIM_SPEC: dict[str, Any] = {
    "slo_targets": {
        "steady_p95_ms_max": 180.0,
        "diurnal_p95_ms_max": 320.0,
        "burst_p95_ms_max": 600.0,
        "burst_drop_rate_max": 0.01,
        "memory_mb_max": 4096.0,
        "cache_hit_ratio_min": 0.72,
    },
    "regimes": {
        "steady": {"rps": 90.0, "base_service_ms": 22.0, "working_set_mb": 900.0},
        "diurnal_peak": {"rps": 165.0, "base_service_ms": 25.0, "working_set_mb": 1400.0},
        "burst_storm": {"rps": 240.0, "base_service_ms": 28.0, "working_set_mb": 1800.0},
    },
}


def evaluate_pipeline_config(config: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic coupled queueing + cache + memory simulator for L2 cyclic tuning."""
    spec = spec or DEFAULT_SIM_SPEC
    targets = spec["slo_targets"]
    regimes = spec["regimes"]

    c = int(config["worker_concurrency"])
    b = int(config["max_batch_size"])
    bt = float(config["batch_timeout_ms"])
    cache_mb = float(config["cache_mem_mb"])
    ttl_s = float(config["cache_ttl_s"])
    retries = int(config["retry_max_attempts"])
    qcap = int(config["queue_capacity"])

    if not (1 <= c <= 64):
        raise ValueError("worker_concurrency must be in [1, 64]")
    if not (1 <= b <= 32):
        raise ValueError("max_batch_size must be in [1, 32]")
    if not (5 <= bt <= 500):
        raise ValueError("batch_timeout_ms must be in [5, 500]")
    if not (128 <= cache_mb <= 8192):
        raise ValueError("cache_mem_mb must be in [128, 8192]")
    if not (10 <= ttl_s <= 3600):
        raise ValueError("cache_ttl_s must be in [10, 3600]")
    if not (0 <= retries <= 5):
        raise ValueError("retry_max_attempts must be in [0, 5]")
    if not (16 <= qcap <= 4096):
        raise ValueError("queue_capacity must be in [16, 4096]")

    # Coupled memory footprint: base + per-worker runtime + batch buffer + cache + queue buffer
    memory_mb = round(380.0 + c * 95.0 + c * b * 6.5 + cache_mb + qcap * 0.35, 2)
    # Effective cache hit ratio grows with cache_mem_mb and ttl_s, saturating near 0.94
    ttl_factor = 1.0 - math.exp(-ttl_s / 180.0)
    regime_results: dict[str, Any] = {}
    for rname, rcfg in regimes.items():
        rps = float(rcfg["rps"])
        base_ms = float(rcfg["base_service_ms"])
        ws_mb = float(rcfg["working_set_mb"])
        hit_ratio = round(min(0.95, 0.92 * (cache_mb / (cache_mb + 0.35 * ws_mb)) * ttl_factor), 4)

        # Batching improves throughput per worker, adds batching wait ~0.45 * batch_timeout_ms,
        # while higher concurrency adds modest lock/context overhead.
        batch_efficiency = 1.0 + 0.58 * math.log2(max(1, b))
        contention_penalty = 1.0 + 0.012 * max(0, c - 8)
        cache_speedup = 1.0 - 0.32 * hit_ratio
        eff_service_ms = (base_ms * contention_penalty * cache_speedup) / batch_efficiency
        capacity_rps = (c * 1000.0) / max(1.0, eff_service_ms * 1.15)
        utilization = rps / max(1e-6, capacity_rps)

        # Queueing & retry amplification under high utilization
        if utilization >= 0.98:
            overflow_factor = (utilization - 0.90) * (1.0 + 0.15 * retries)
            raw_drop = max(0.0, min(0.85, overflow_factor * (120.0 / max(16.0, float(qcap)))))
            queue_wait_ms = 420.0 + 900.0 * (utilization - 0.95) + 0.18 * qcap
        else:
            raw_drop = max(0.0, (utilization - 0.85) * 0.08 * math.exp(-qcap / 320.0))
            queue_wait_ms = (utilization / max(0.04, 1.0 - min(0.95, utilization))) * eff_service_ms * 1.6

        # Retries absorb transient drops up to a point, but add tail latency under saturation
        drop_rate = round(raw_drop / (1.0 + 0.85 * retries), 5)
        batch_wait_ms = 0.0 if b == 1 else min(bt, 0.45 * bt + 1000.0 * (b - 1) / max(1.0, rps))
        p95_ms = round(base_ms * cache_speedup + batch_wait_ms + queue_wait_ms * (1.0 + 0.06 * retries), 2)
        regime_results[rname] = {
            "rps": rps,
            "capacity_rps": round(capacity_rps, 2),
            "utilization": round(utilization, 4),
            "cache_hit_ratio": hit_ratio,
            "p95_ms": p95_ms,
            "drop_rate": drop_rate,
        }

    slo_results = {
        "steady_p95_ms": regime_results["steady"]["p95_ms"] <= targets["steady_p95_ms_max"],
        "diurnal_p95_ms": regime_results["diurnal_peak"]["p95_ms"] <= targets["diurnal_p95_ms_max"],
        "burst_p95_ms": regime_results["burst_storm"]["p95_ms"] <= targets["burst_p95_ms_max"],
        "burst_drop_rate": regime_results["burst_storm"]["drop_rate"] <= targets["burst_drop_rate_max"],
        "memory_mb": memory_mb <= targets["memory_mb_max"],
        "cache_hit_ratio": regime_results["diurnal_peak"]["cache_hit_ratio"] >= targets["cache_hit_ratio_min"],
    }
    failed_slos = [k for k, ok in slo_results.items() if not ok]
    return {
        "memory_mb": memory_mb,
        "regimes": regime_results,
        "slo_targets": targets,
        "slo_results": slo_results,
        "failed_slos": failed_slos,
        "all_slos_met": len(failed_slos) == 0,
    }


SIM_EVAL_MANIFEST: dict[str, Any] = {
    "name": "sim.eval",
    "version": "0.1.0",
    "description": (
        "Deterministic pipeline configuration simulator (op=evaluate/history). "
        "Evaluates config/pipeline.json across steady, diurnal_peak, and burst_storm regimes."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["evaluate", "history"]},
            "config_path": {"type": "string"},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["evaluate", "history"],
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_deterministic_sim",
    "license": "CC-BY-4.0",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_deterministic",
}


class SimEvalAdapter:
    """Deterministic coupled system simulator for L2 cyclic optimization."""

    name = "sim.eval"

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.manifest = dict(SIM_EVAL_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = Path(initial_source).resolve() if initial_source is not None else None
        self.options = dict(options or {})
        self.history_path = self.workspace / "sim_history.jsonl"
        self.spec = self._load_spec()
        self.last_meta: dict[str, Any] = {
            "exec_mode": "local_deterministic",
            "network_path": "local",
        }

    def _load_spec(self) -> dict[str, Any]:
        if isinstance(self.options.get("spec"), dict):
            return self.options["spec"]
        if self.initial_source is not None:
            cand = self.initial_source.parent / "hidden_sim_spec.json"
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))
        return DEFAULT_SIM_SPEC

    def _resolve(self, rel: str) -> Path:
        target = (self.workspace / str(rel or "").strip()).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError(f"path escapes workspace: {rel}")
        return target

    def _load_history(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op") or "")
        self.last_meta = {"exec_mode": "local_deterministic", "network_path": "local"}
        if op == "history":
            rows = self._load_history()
            return json.dumps({"ok": True, "rounds": len(rows), "history": rows}, ensure_ascii=False, sort_keys=True)
        if op != "evaluate":
            raise ValueError(f"unknown op for sim.eval: {op!r}")

        cfg_rel = str(args.get("config_path") or "config/pipeline.json").strip()
        cfg_path = self._resolve(cfg_rel)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"config file not found: {cfg_rel}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("pipeline config must be a JSON object")

        result = evaluate_pipeline_config(config, self.spec)
        history = self._load_history()
        record = {
            "round": len(history) + 1,
            "config_path": cfg_path.relative_to(self.workspace).as_posix(),
            "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:16],
            "config": config,
            **result,
        }
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return json.dumps(record, ensure_ascii=False, sort_keys=True)

    def reset(self) -> dict[str, Any]:
        if self.history_path.exists():
            self.history_path.unlink()
        return {"ok": True, "name": self.name, "reset_policy": "copy_initial_state"}

    def snapshot(self) -> dict[str, Any]:
        if not self.history_path.is_file():
            return {"files": 0, "digest": hashlib.sha256(b"").hexdigest()[:16]}
        return {"files": 1, "digest": hashlib.sha256(self.history_path.read_bytes()).hexdigest()[:16]}

    def health(self) -> dict[str, Any]:
        return {"ok": True, "name": self.name, "rounds": len(self._load_history())}
