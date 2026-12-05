"""B1.1 tests: read-only SQLite adapter, policy, and footprints."""

from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path

from runner.tools import SqliteAdapter, ToolRuntime, build_registry


class SqliteAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("tests/_tmp_sqlite")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.workspace = (self.tmp / "workspace").resolve()
        (self.workspace / "data").mkdir(parents=True)
        self.db = self.workspace / "data" / "test.db"
        conn = sqlite3.connect(self.db)
        conn.execute(
            "CREATE TABLE items ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, region TEXT, amount INTEGER, payload BLOB)"
        )
        conn.executemany(
            "INSERT INTO items (region, amount, payload) VALUES (?, ?, ?)",
            [
                ("east", 10, b"\x01\x02"),
                ("west", 20, None),
                ("east", 30, b""),
                ("north", 40, None),
                ("south", 50, None),
            ],
        )
        conn.commit()
        conn.close()
        self.adapter = SqliteAdapter(self.workspace)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, **kwargs):
        return self.adapter.call({"db": "data/test.db", **kwargs})

    def test_query_columns_rows_and_limit(self) -> None:
        out = json.loads(self.call(
            op="query",
            sql="SELECT id, region, amount FROM items ORDER BY id",
            limit=2,
        ))
        self.assertEqual(out["columns"], ["id", "region", "amount"])
        self.assertEqual(out["rows"], [[1, "east", 10], [2, "west", 20]])
        self.assertEqual(out["row_count"], 2)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["limit"], 2)

    def test_parameterized_query_and_default_limit(self) -> None:
        out = json.loads(self.call(
            op="query",
            sql="SELECT COUNT(*) FROM items WHERE region = ?",
            params=["east"],
        ))
        self.assertEqual(out["rows"], [[2]])
        full = json.loads(self.call(op="query", sql="SELECT id FROM items ORDER BY id"))
        self.assertEqual(full["row_count"], 5)
        self.assertFalse(full["truncated"])

    def test_empty_result_keeps_columns(self) -> None:
        out = json.loads(self.call(
            op="query",
            sql="SELECT id, region FROM items WHERE region = ?",
            params=["nowhere"],
        ))
        self.assertEqual(out["columns"], ["id", "region"])
        self.assertEqual(out["rows"], [])
        self.assertEqual(out["row_count"], 0)

    def test_tables_excludes_sqlite_internal_and_schema(self) -> None:
        tables = json.loads(self.call(op="tables"))
        self.assertEqual(tables["tables"], ["items"])
        schema = json.loads(self.call(op="schema", table="items"))
        self.assertEqual(schema["table"], "items")
        self.assertIn("CREATE TABLE items", schema["sql"])
        with self.assertRaises(ValueError):
            self.call(op="schema", table="missing")

    def test_blob_values_are_hex(self) -> None:
        out = json.loads(self.call(
            op="query",
            sql="SELECT payload FROM items WHERE id = 1",
        ))
        self.assertEqual(out["rows"], [["0102"]])

    def test_rejects_writes_pragma_and_attach(self) -> None:
        bad = [
            "INSERT INTO items (region, amount) VALUES ('x', 1)",
            "PRAGMA table_info(items)",
            "ATTACH DATABASE 'other.db' AS other",
        ]
        for sql in bad:
            with self.assertRaises(ValueError, msg=sql):
                self.call(op="query", sql=sql)
        with self.assertRaises(sqlite3.DatabaseError):
            self.call(
                op="query",
                sql="WITH x AS (SELECT 1) INSERT INTO items (region, amount) SELECT 'x', 1",
            )
        count = json.loads(self.call(op="query", sql="SELECT COUNT(*) FROM items"))
        self.assertEqual(count["rows"], [[5]])

    def test_rejects_bad_db_paths(self) -> None:
        with self.assertRaises(ValueError):
            self.adapter.call({"op": "query", "db": str(self.db), "sql": "SELECT 1"})
        with self.assertRaises(ValueError):
            self.adapter.call({"op": "query", "db": "../outside.db", "sql": "SELECT 1"})
        with self.assertRaises(FileNotFoundError):
            self.adapter.call({"op": "query", "db": "data/missing.db", "sql": "SELECT 1"})

    def test_reset_snapshot_and_health(self) -> None:
        snap = self.adapter.snapshot()
        self.assertEqual(snap["files"], 1)
        self.assertEqual(len(snap["digest"]), 16)
        self.assertEqual(snap["db_files"][0]["path"], "data/test.db")
        reset = self.adapter.reset()
        self.assertEqual(reset, {"ok": True, "name": "sqlite", "reset_policy": "none"})
        self.assertTrue(json.loads(self.call(op="query", sql="SELECT COUNT(*) FROM items"))["rows"])
        health = self.adapter.health()
        self.assertTrue(health["read_only"])
        self.assertTrue(health["sqlite_version"])

    def test_runtime_policy_and_footprint(self) -> None:
        registry = build_registry(self.workspace, None, ["fs", "sqlite"])
        runtime = ToolRuntime(
            self.workspace,
            allowed=["fs", "sqlite"],
            registry=registry,
            sampling={"hz": 50},
        )
        missing = runtime.call("sqlite", {"op": "query", "db": "data/test.db"})
        self.assertEqual(missing.status, "error")
        self.assertEqual(missing.failure_origin, "policy")
        self.assertIn("'sql'", missing.error)
        ok = runtime.call(
            "sqlite",
            {"op": "query", "db": "data/test.db", "sql": "SELECT COUNT(*) FROM items"},
        )
        self.assertEqual(ok.status, "ok")
        self.assertEqual(ok.meta["db"], "data/test.db")
        self.assertEqual(ok.client_footprint["sampling_hz"], 50)
        self.assertIn("cpu_ms", ok.client_footprint)
        self.assertIn("rss_peak_mb", ok.client_footprint)
        self.assertTrue(ok.idempotency_key)
        self.assertEqual(runtime.tool_versions(), {"fs": "0.1.0", "sqlite": "0.1.0"})


if __name__ == "__main__":
    unittest.main()
