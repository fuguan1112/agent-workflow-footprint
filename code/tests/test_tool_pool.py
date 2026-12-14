"""Pilot v1.0 tool pool: sizes, mock marking, registry wiring."""

from __future__ import annotations

import json
import unittest
import uuid
from pathlib import Path

from runner.tool_pool import (
    CORE_RESEARCH,
    CORE_SWE,
    DISTRACTOR_MANIFESTS,
    MOCK_MANIFESTS,
    resolve_profile,
)
from runner.tools import ToolRegistry, ToolRuntime, build_registry


class ToolPoolSizesTest(unittest.TestCase):
    def test_distractor_catalog_is_36_unique_names(self) -> None:
        names = [item["name"] for item in DISTRACTOR_MANIFESTS]
        self.assertEqual(len(names), 36)
        self.assertEqual(len(set(names)), 36)
        self.assertEqual(set(names), set(MOCK_MANIFESTS))

    def test_oracle_is_exactly_core(self) -> None:
        self.assertEqual(resolve_profile(CORE_RESEARCH, "oracle"), CORE_RESEARCH)
        self.assertEqual(resolve_profile(CORE_RESEARCH, None), CORE_RESEARCH)

    def test_pool_sizes_and_prefix(self) -> None:
        for core in (CORE_RESEARCH, CORE_SWE):
            pool20 = resolve_profile(core, "pool20")
            pool40 = resolve_profile(core, "pool40")
            self.assertEqual(len(pool20), 20)
            self.assertEqual(len(pool40), 40)
            self.assertEqual(pool20[: len(core)], core)
            self.assertEqual(pool40[:20], pool20)
            self.assertEqual(len(set(pool40)), 40)

    def test_four_tool_task_still_reaches_40(self) -> None:
        core = ["filesystem.mcp", "python.local", "stage.mark", "gate.request"]
        pool20 = resolve_profile(core, "pool20")
        pool40 = resolve_profile(core, "pool40")
        self.assertEqual(len(pool20), 20)
        self.assertEqual(len(pool40), 40)
        self.assertEqual(pool40[:20], pool20)
        self.assertEqual(len(set(pool40)), 40)

    def test_unknown_profile_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_profile(CORE_RESEARCH, "pool999")


class MockToolTest(unittest.TestCase):
    def test_mock_call_is_labelled_non_authoritative(self) -> None:
        root = Path(__file__).resolve().parents[1] / "runs" / "_test_tool_pool" / uuid.uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        registry = build_registry(
            root, None, ["web.search"], service_registry=None,
        )
        runtime = ToolRuntime(
            root, allowed=["web.search"], registry=registry,
            measurement_location="local_baremetal",
        )
        obs = runtime.call("web.search", {"query": "penguins"})
        self.assertEqual(obs.status, "ok")
        payload = json.loads(obs.content)
        self.assertTrue(payload["mock"])
        self.assertTrue(obs.meta["mock"])
        self.assertFalse(obs.meta["authoritative"])
        self.assertEqual(obs.meta["network_path"], "mock")
        self.assertEqual(obs.meta["exec_mode"], "mock_local")
        self.assertGreaterEqual(obs.meta["execution_wall_time_ms"], 0.0)
        self.assertIn("serialization_ms", obs.meta)

    def test_unknown_real_tool_still_fails(self) -> None:
        root = Path(__file__).resolve().parents[1] / "runs" / "_test_tool_pool" / uuid.uuid4().hex
        root.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(ValueError):
            build_registry(root, None, ["not.a.real.tool"])


if __name__ == "__main__":
    unittest.main()
