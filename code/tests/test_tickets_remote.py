"""Remote-endpoint tests for the ticket adapter; no cloud account required.

The test starts runner/ticket_service.py as a standalone process (exactly the
file the deployment guide uploads) and points the adapter at it with
remote_base_url.  That proves the remote code path without claiming a cloud
measurement.
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

from runner.contracts import validate_episode, validate_task
from runner.tools import TicketsApiAdapter, ToolRuntime, build_registry

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "tests" / "_tmp_tickets_remote"
SERVICE = ROOT / "runner" / "ticket_service.py"
TASKS = ROOT / "tasks"
EPISODES = ROOT / "episodes"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_world(world: Path) -> None:
    tickets = world / "tickets"
    tickets.mkdir(parents=True, exist_ok=True)
    state = {
        "schema_version": 1,
        "tickets": {
            "T-4001": {
                "ticket_id": "T-4001",
                "priority": "normal",
                "status": "pending",
                "assignee": "",
                "notes": [],
            }
        },
        "refunds": [],
        "audit": [],
        "idempotency": {},
    }
    (tickets / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


class RemoteTicketAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        world = TMP / "remote-world"
        _write_world(world)
        self.workspace = TMP / "workspace"
        self.workspace.mkdir(parents=True)
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(SERVICE),
                "--world-dir",
                str(world),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._wait_health()

    def tearDown(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        shutil.rmtree(TMP, ignore_errors=True)

    def _wait_health(self) -> None:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if self.process.poll() is not None:
                self.fail("ticket service exited before becoming healthy")
            try:
                with urllib.request.urlopen(f"{self.base}/health", timeout=0.5) as response:
                    if int(response.status) == 200:
                        return
            except Exception:
                time.sleep(0.05)
        self.fail("ticket service did not become healthy")

    def test_remote_adapter_never_spawns_a_local_service(self) -> None:
        adapter = TicketsApiAdapter(self.workspace, None, {"remote_base_url": self.base})
        try:
            self.assertIsNone(adapter._process)
            first = json.loads(adapter.call({"op": "get_ticket", "ticket_id": "T-4001"}))
            self.assertEqual(first["priority"], "normal")
            self.assertEqual(first["status"], "pending")

            adapter.call(
                {
                    "op": "patch_ticket",
                    "ticket_id": "T-4001",
                    "priority": "high",
                    "status": "open",
                    "note": "remote hello",
                }
            )
            meta = dict(adapter.last_meta)
            self.assertEqual(meta["network_path"], "remote_http")
            self.assertEqual(meta["exec_mode"], "remote_http")
            self.assertFalse(meta["authoritative"])
            self.assertTrue(meta["remote_tool"])
            self.assertEqual(meta["remote_base_url"], self.base)
            self.assertEqual(meta["server_instance"], self.base)
            self.assertIsNone(adapter._process)

            updated = json.loads(adapter.call({"op": "get_ticket", "ticket_id": "T-4001"}))
            self.assertEqual(updated["priority"], "high")
            self.assertEqual(updated["status"], "open")
            self.assertEqual(updated["notes_count"], 1)

            reset = adapter.reset()
            self.assertEqual(reset["reset_policy"], "remote_endpoint_reset")
            after = json.loads(adapter.call({"op": "get_ticket", "ticket_id": "T-4001"}))
            self.assertEqual(after["priority"], "normal")
            self.assertEqual(after["status"], "pending")
            self.assertEqual(after["notes_count"], 0)
        finally:
            adapter.close()
        # close() must not stop a service the episode does not own.
        with urllib.request.urlopen(f"{self.base}/health", timeout=2) as response:
            self.assertEqual(int(response.status), 200)

    def test_remote_policy_failure_keeps_remote_label(self) -> None:
        registry = build_registry(
            self.workspace,
            None,
            ["tickets.api"],
            tool_options={"tickets.api": {"remote_base_url": self.base}},
        )
        try:
            runtime = ToolRuntime(self.workspace, allowed=["tickets.api"], registry=registry)
            observation = runtime.call("tickets.api", {"op": "get_ticket"})
            self.assertEqual(observation.status, "error")
            self.assertIn("ticket_id", observation.error)
            self.assertEqual(observation.meta["network_path"], "remote_http")
            self.assertEqual(observation.meta["exec_mode"], "remote_http")
            self.assertFalse(observation.meta["authoritative"])
            self.assertTrue(observation.meta["remote_tool"])
            self.assertEqual(observation.meta["remote_base_url"], self.base)
        finally:
            registry.close()

    def test_unreachable_endpoint_fails_with_a_clear_error(self) -> None:
        port = _free_port()
        adapter = TicketsApiAdapter(
            self.workspace, None, {"remote_base_url": f"http://127.0.0.1:{port}"}
        )
        with self.assertRaises(RuntimeError) as caught:
            adapter.call({"op": "get_ticket", "ticket_id": "T-4001"})
        self.assertIn("remote endpoint unreachable", str(caught.exception))
        self.assertIsNone(adapter._process)


class RemoteTicketContractTest(unittest.TestCase):
    def test_remote_task_and_episode_are_valid(self) -> None:
        task = json.loads((TASKS / "customer-tickets-004" / "task.json").read_text(encoding="utf-8"))
        episode = json.loads(
            (EPISODES / "customer-tickets-004-remote-deepseek-01.yaml").read_text(encoding="utf-8")
        )
        validate_task(task)
        validate_episode(episode)
        options = episode["tool_options"]["tickets.api"]
        self.assertTrue(options["remote_tool"])
        self.assertTrue(str(options["remote_base_url"]).startswith("http://"))
        self.assertEqual(task["budget"]["max_tokens"], 100000)
        self.assertEqual(task["planner"]["max_tokens"], 100000)
        names = {check.get("name") for check in task["success_check"]}
        self.assertIn("remote_tool_called", names)
        self.assertIn("remote_http_exec_mode", names)
        self.assertIn("remote_not_authoritative", names)
