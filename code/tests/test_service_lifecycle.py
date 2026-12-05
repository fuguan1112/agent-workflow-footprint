"""Service lifecycle: registration, process-tree shutdown, port checks."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

from runner.service_registry import (
    ServiceRegistry,
    pid_alive,
    port_in_use,
    preflight_services,
)
from runner.tools import FilesystemMcpAdapter, TicketsApiAdapter

HERE = Path(__file__).resolve().parent
TMP = HERE / "_tmp_service_lifecycle"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_listening(port: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_in_use(port):
            return True
        time.sleep(0.05)
    return False


class ServiceLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(TMP, ignore_errors=True)

    def _ticket_world(self) -> Path:
        workspace = TMP / "ticket-workspace"
        state = workspace / "world" / "tickets" / "state.json"
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps({
            "schema_version": 1,
            "tickets": {
                "T-1001": {
                    "ticket_id": "T-1001",
                    "priority": "normal",
                    "status": "pending",
                    "assignee": "",
                    "notes": [],
                }
            },
            "refunds": [],
            "audit": [],
            "idempotency": {},
        }), encoding="utf-8")
        return workspace

    def test_ticket_adapter_registers_pid_port_and_reclaims_port(self) -> None:
        registry = ServiceRegistry(TMP / "service_registry.json", run_id="ticket-test")
        adapter = TicketsApiAdapter(
            self._ticket_world(), None, {}, service_registry=registry,
        )
        try:
            adapter.call({"op": "get_ticket", "ticket_id": "T-1001"})
            running = registry.snapshot()
            self.assertEqual(len(running), 1)
            entry = running[0]
            self.assertEqual(entry["service_id"], "tickets.api")
            self.assertEqual(entry["status"], "running")
            self.assertEqual(entry["kind"], "http")
            self.assertGreater(entry["pid"], 0)
            self.assertGreater(entry["port"], 0)
            self.assertTrue(pid_alive(entry["pid"]))
            self.assertTrue(port_in_use(entry["port"]))
            stopped_at = entry["started_at"]
            self.assertTrue(stopped_at.endswith("Z"))
        finally:
            adapter.close()

        stopped = registry.snapshot()[0]
        self.assertEqual(stopped["status"], "stopped")
        self.assertTrue(stopped["port_released"])
        self.assertFalse(stopped["port_release_failed"])
        self.assertIn("stop_result", stopped)
        self.assertFalse(port_in_use(entry["port"]))

    def test_preflight_kills_previous_service_and_reports_released_port(self) -> None:
        run_dir = TMP / "previous-run"
        run_dir.mkdir()
        port = free_port()
        process = subprocess.Popen(
            [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
            cwd=str(TMP),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.assertTrue(wait_listening(port), "preflight fixture server did not start")
        registry = ServiceRegistry(run_dir / "service_registry.json", run_id="old")
        registry.register(
            "dummy.http", process.pid, port=port, kind="http",
            command=["python", "-m", "http.server", str(port)],
        )

        report = preflight_services(run_dir)

        self.assertEqual(report["checked"], 1)
        self.assertEqual(len(report["alive"]), 1)
        self.assertEqual(len(report["killed"]), 1)
        self.assertEqual(report["killed"][0]["pid"], process.pid)
        self.assertTrue(report["ports_released"])
        self.assertFalse(report["port_release_failed"])
        self.assertFalse(report["warnings"])
        process.wait(timeout=5)
        self.assertFalse(port_in_use(port))

    def test_mcp_adapter_registers_stdio_process_and_closes_it(self) -> None:
        registry = ServiceRegistry(TMP / "service_registry.json", run_id="mcp-test")
        adapter = FilesystemMcpAdapter(
            TMP / "mcp-workspace", None, service_registry=registry,
        )
        try:
            running = registry.snapshot()
            self.assertEqual(len(running), 1)
            self.assertEqual(running[0]["service_id"], "filesystem.mcp")
            self.assertEqual(running[0]["kind"], "stdio_mcp")
            self.assertIsNone(running[0]["port"])
            self.assertTrue(pid_alive(running[0]["pid"]))
        finally:
            adapter.close()
        stopped = registry.snapshot()[0]
        self.assertEqual(stopped["status"], "stopped")
        self.assertTrue(stopped["port_released"])
        self.assertFalse(pid_alive(stopped["pid"]))


if __name__ == "__main__":
    unittest.main()
