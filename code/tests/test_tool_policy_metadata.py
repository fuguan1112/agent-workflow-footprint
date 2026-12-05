"""Policy failures must keep the tool's real local/remote labels."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from runner.tools import TicketsApiAdapter, ToolRegistry, ToolRuntime


class PolicyMetadataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).parent / "_tmp_policy_metadata"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_local_policy_failure_is_authoritative_local(self) -> None:
        adapter = TicketsApiAdapter(self.root)
        runtime = ToolRuntime(
            self.root,
            allowed=["tickets.api"],
            registry=ToolRegistry([adapter]),
        )
        observation = runtime.call("tickets.api", {"op": "patch_ticket"})

        self.assertEqual(observation.status, "error")
        self.assertEqual(observation.failure_origin, "policy")
        self.assertTrue(observation.meta["authoritative"])
        self.assertEqual(observation.meta["exec_mode"], "local_http")
        self.assertEqual(observation.meta["network_path"], "local")
        self.assertFalse(observation.meta["remote_tool"])

    def test_remote_policy_failure_keeps_loopback_labels(self) -> None:
        adapter = TicketsApiAdapter(self.root, options={"remote_tool": True})
        runtime = ToolRuntime(
            self.root,
            allowed=["tickets.api"],
            registry=ToolRegistry([adapter]),
        )
        observation = runtime.call("tickets.api", {"op": "get_ticket"})

        self.assertEqual(observation.status, "error")
        self.assertEqual(observation.failure_origin, "policy")
        self.assertFalse(observation.meta["authoritative"])
        self.assertEqual(observation.meta["exec_mode"], "local_http")
        self.assertEqual(observation.meta["network_path"], "local_loopback_twin")
        self.assertTrue(observation.meta["remote_tool"])


if __name__ == "__main__":
    unittest.main()
