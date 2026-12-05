"""B1.2 tests: local stdio protocol adapters for filesystem and SQLite."""

from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path

from runner.tools import (
    FilesystemMcpAdapter,
    SqliteMcpAdapter,
    ToolRuntime,
    build_registry,
)


class McpAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path("tests/_tmp_mcp")
        if self.root.exists():
            shutil.rmtree(self.root)
        self.workspace = (self.root / "workspace").resolve()
        self.initial = (self.root / "initial").resolve()
        (self.workspace / "data").mkdir(parents=True)
        (self.initial / "data").mkdir(parents=True)
        (self.initial / "data" / "seed.txt").write_text("seed", encoding="utf-8")
        db = self.workspace / "data" / "test.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, region TEXT, amount INTEGER)")
        conn.executemany(
            "INSERT INTO items (region, amount) VALUES (?, ?)",
            [("east", 10), ("west", 20)],
        )
        conn.commit()
        conn.close()
        shutil.copy2(db, self.initial / "data" / "test.db")
        self.adapters = []

    def tearDown(self) -> None:
        for adapter in self.adapters:
            adapter.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def test_filesystem_protocol_roundtrip_and_reset(self) -> None:
        adapter = FilesystemMcpAdapter(self.workspace, self.initial)
        self.adapters.append(adapter)
        listed = adapter.list_tools()
        self.assertEqual(listed[0]["name"], "filesystem.mcp")
        self.assertEqual(listed[0]["exec_mode"], "mcp_stdio")
        adapter.call({"op": "write", "path": "out/a.txt", "content": "hello"})
        self.assertEqual(adapter.call({"op": "read", "path": "out/a.txt"}), "hello")
        self.assertIn("DIR data", adapter.call({"op": "list", "path": "."}))
        snapshot = adapter.snapshot()
        self.assertGreaterEqual(snapshot["files"], 2)
        health = adapter.health()
        self.assertTrue(health["ok"])
        adapter.reset()
        self.assertFalse((self.workspace / "out" / "a.txt").exists())
        self.assertTrue((self.workspace / "data" / "seed.txt").exists())

    def test_sqlite_protocol_query_execute_and_reset(self) -> None:
        adapter = SqliteMcpAdapter(self.workspace, self.initial)
        self.adapters.append(adapter)
        out = json.loads(
            adapter.call(
                {
                    "op": "query",
                    "db": "data/test.db",
                    "sql": "SELECT region, amount FROM items ORDER BY id",
                }
            )
        )
        self.assertEqual(out["columns"], ["region", "amount"])
        self.assertEqual(out["rows"], [["east", 10], ["west", 20]])
        tables = json.loads(adapter.call({"op": "tables", "db": "data/test.db"}))
        self.assertEqual(tables["tables"], ["items"])
        schema = json.loads(
            adapter.call({"op": "schema", "db": "data/test.db", "table": "items"})
        )
        self.assertEqual(schema["table"], "items")
        self.assertIn("CREATE TABLE items", schema["sql"])
        wrote = json.loads(
            adapter.call(
                {
                    "op": "execute",
                    "db": "data/test.db",
                    "sql": "INSERT INTO items (region, amount) VALUES (?, ?)",
                    "params": ["north", 30],
                }
            )
        )
        self.assertEqual(wrote["row_count"], 1)
        after = json.loads(
            adapter.call(
                {
                    "op": "query",
                    "db": "data/test.db",
                    "sql": "SELECT COUNT(*) FROM items",
                }
            )
        )
        self.assertEqual(after["rows"], [[3]])
        adapter.reset()
        restored = json.loads(
            adapter.call(
                {
                    "op": "query",
                    "db": "data/test.db",
                    "sql": "SELECT COUNT(*) FROM items",
                }
            )
        )
        self.assertEqual(restored["rows"], [[2]])

    def test_sqlite_protocol_policy_error_is_value_error(self) -> None:
        adapter = SqliteMcpAdapter(self.workspace, self.initial)
        self.adapters.append(adapter)
        with self.assertRaises(ValueError):
            adapter.call(
                {
                    "op": "query",
                    "db": "data/test.db",
                    "sql": "INSERT INTO items (region) VALUES ('bad')",
                }
            )
        with self.assertRaises(ValueError):
            adapter.call({"op": "query", "db": "../escape.db", "sql": "SELECT 1"})

    def test_registry_runtime_footprint_for_protocol_tool(self) -> None:
        registry = build_registry(
            self.workspace,
            self.initial,
            ["filesystem.mcp", "sqlite.mcp"],
        )
        self.addCleanup(registry.close)
        runtime = ToolRuntime(
            self.workspace,
            allowed=list(registry.names()),
            initial_source=self.initial,
            registry=registry,
            sampling={"hz": 50},
        )
        self.assertEqual(registry.tool_versions()["sqlite.mcp"], "0.2.0")
        result = runtime.call(
            "sqlite.mcp",
            {"op": "query", "db": "data/test.db", "sql": "SELECT COUNT(*) FROM items"},
        )
        self.assertEqual(result.status, "ok")
        self.assertIn("[[2]]", result.content)
        self.assertTrue(result.meta["authoritative"])
        self.assertEqual(result.meta["exec_mode"], "mcp_stdio")
        self.assertGreaterEqual(result.client_footprint["sampling_hz"], 20)
        self.assertIsNotNone(result.client_footprint["cpu_ms"])
        self.assertIsNotNone(result.client_footprint["rss_peak_mb"])

    def test_registry_manifests_expose_protocol_names(self) -> None:
        registry = build_registry(
            self.workspace,
            self.initial,
            ["filesystem.mcp", "sqlite.mcp"],
        )
        self.addCleanup(registry.close)
        manifests = registry.manifests()
        self.assertEqual(set(manifests), {"filesystem.mcp", "sqlite.mcp"})
        self.assertEqual(manifests["filesystem.mcp"]["exec_mode"], "mcp_stdio")
        self.assertEqual(manifests["sqlite.mcp"]["exec_mode"], "mcp_stdio")
        self.assertIn("mcp_stdio_jsonrpc_subset", manifests["sqlite.mcp"]["protocol"])
