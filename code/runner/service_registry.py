"""Track child services and forcibly reclaim their process trees and ports.

One episode writes service_registry.json into its run directory.  The next
run reads that file before deleting the directory, terminates any process that
is still alive, and checks that its TCP port is really closed.  This replaces
"wait and hope" with explicit ownership and a visible failure record.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # psutil is already a project dependency; keep a stdlib fallback.
    import psutil
except Exception:  # pragma: no cover - only used on minimal deployments
    psutil = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def pid_alive(pid: int) -> bool:
    """Return True only for a live process, not a reused or zombie pid."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if psutil is not None:
        try:
            process = psutil.Process(pid)
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def port_in_use(port: int | None, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    """A listening socket answers connect_ex with 0; TIME_WAIT does not."""
    if not port:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return int(sock.connect_ex((host, int(port)))) == 0
    except OSError:
        return False


def wait_port_released(port: int | None, timeout: float = 5.0) -> bool:
    if not port:
        return True
    deadline = time.time() + max(0.0, timeout)
    while time.time() < deadline:
        if not port_in_use(port):
            return True
        time.sleep(0.1)
    return not port_in_use(port)


def terminate_process_tree(pid: int, timeout: float = 5.0) -> dict[str, Any]:
    """Terminate children first, then the parent; fall back to taskkill on Windows.

    An MCP server or an HTTP server can leave a child behind.  The result is a
    record, not a silent boolean, so run_meta can show what was reclaimed.
    """
    result: dict[str, Any] = {
        "pid": int(pid) if str(pid).lstrip("-").isdigit() else pid,
        "terminated": False,
        "killed": False,
        "method": "",
    }
    if not pid_alive(int(pid) if str(pid).lstrip("-").isdigit() else -1):
        result["already_exited"] = True
        return result

    if psutil is not None:
        try:
            parent = psutil.Process(int(pid))
            processes = parent.children(recursive=True)
            processes.append(parent)
            for process in processes:
                try:
                    process.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            _, alive = psutil.wait_procs(processes, timeout=max(0.1, timeout))
            for process in alive:
                result["killed"] = True
                try:
                    process.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            psutil.wait_procs(alive, timeout=max(0.1, timeout))
            result["terminated"] = True
            result["method"] = "psutil_tree"
            return result
        except Exception:
            pass

    if os.name == "nt":
        completed = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            text=True,
            timeout=max(1.0, timeout + 2.0),
        )
        result["method"] = "taskkill"
        result["terminated"] = completed.returncode == 0
        return result

    try:
        os.kill(int(pid), signal.SIGTERM)
        result["terminated"] = True
        result["method"] = "sigterm"
    except OSError:
        pass
    return result


class ServiceRegistry:
    """JSON-backed process registry for one episode run."""

    def __init__(self, path: str | Path, run_id: str = "") -> None:
        self.path = Path(path)
        self.run_id = str(run_id)
        self._lock = threading.RLock()
        self._services: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        rows = payload.get("services") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return
        for row in rows:
            if isinstance(row, dict) and row.get("service_id"):
                self._services[str(row["service_id"])] = dict(row)

    def _write_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "run_id": self.run_id,
            "updated_at": utc_now(),
            "services": self.snapshot(),
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def register(
        self,
        service_id: str,
        pid: int,
        *,
        port: int | None = None,
        kind: str = "",
        command: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        service_id = str(service_id)
        with self._lock:
            entry = {
                "service_id": service_id,
                "pid": int(pid),
                "port": int(port) if port else None,
                "kind": str(kind),
                "command": [str(item) for item in (command or [])],
                "run_id": self.run_id,
                "started_at": utc_now(),
                "status": "running",
                "port_released": None,
                "port_release_failed": False,
                **(extra or {}),
            }
            self._services[service_id] = entry
            self._write_locked()
            return dict(entry)

    def unregister(
        self,
        service_id: str,
        *,
        status: str = "stopped",
        port_released: bool | None = None,
        port_release_failed: bool = False,
        stop_result: dict[str, Any] | None = None,
    ) -> None:
        service_id = str(service_id)
        with self._lock:
            entry: dict[str, Any] = dict(
                self._services.get(service_id) or {"service_id": service_id}
            )
            entry.update({
                "status": str(status),
                "stopped_at": utc_now(),
                "port_released": port_released,
                "port_release_failed": bool(port_release_failed),
            })
            if stop_result is not None:
                entry["stop_result"] = dict(stop_result)
            self._services[service_id] = entry
            self._write_locked()

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(self._services[key])
                for key in sorted(self._services)
            ]

    def port_release_failures(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(entry)
                for entry in self._services.values()
                if entry.get("port_release_failed")
            ]


def _read_previous_entries(run_dir: Path) -> list[dict[str, Any]]:
    registry_path = run_dir / "service_registry.json"
    if registry_path.exists():
        try:
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
            rows = payload.get("services") if isinstance(payload, dict) else None
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, dict)]
        except (OSError, json.JSONDecodeError):
            pass
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            rows = payload.get("services") if isinstance(payload, dict) else None
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, dict)]
        except (OSError, json.JSONDecodeError):
            pass
    return []


def preflight_services(run_dir: str | Path) -> dict[str, Any]:
    """Kill live services from a previous run and verify their ports are free."""
    root = Path(run_dir)
    report: dict[str, Any] = {
        "run_dir": str(root),
        "checked": 0,
        "alive": [],
        "killed": [],
        "ports_released": [],
        "port_release_failed": [],
        "warnings": [],
    }
    for entry in _read_previous_entries(root):
        report["checked"] += 1
        service_id = str(entry.get("service_id") or "unknown")
        pid = int(entry.get("pid") or 0)
        port = int(entry.get("port") or 0)
        if pid and pid_alive(pid):
            report["alive"].append({"service_id": service_id, "pid": pid, "port": port})
            stop = terminate_process_tree(pid, timeout=5.0)
            report["killed"].append({
                "service_id": service_id, "pid": pid, "port": port, "stop": stop,
            })
        if port:
            released = wait_port_released(port, timeout=5.0)
            if released:
                report["ports_released"].append({"service_id": service_id, "port": port})
            else:
                report["port_release_failed"].append({
                    "service_id": service_id, "pid": pid, "port": port,
                })
                report["warnings"].append(
                    f"port {port} for {service_id} is still listening after preflight"
                )
    return report
