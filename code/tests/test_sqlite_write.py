"""B1.2 tests: read-write SQLite adapter, transactions, reset and policy."""

from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path

from runner.tools import ToolRuntime, WritableSqliteAdapter, build_registry


class WritableSqliteAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path("tests/_tmp_sqlite_write")
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.initial = (self.tmp / "initial").resolve()
        (self.initial / "data").mkdir(parents=True)
        initial_db = self.initial / "data" / "test.db"
        conn = sqlite3.connect(initial_db)
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, region TEXT, amount INTEGER)")
        conn.executemany(
            "INSERT INTO items (region, amount) VALUES (?, ?)",
            [("east", 10), ("west", 20)],
        )
        conn.commit()
        conn.close()
        self.workspace = (self.tmp / "workspace").resolve()
        shutil.copytree(self.initial, self.workspace, dirs_exist_ok=True)
        self.adapter = WritableSqliteAdapter(self.workspace, self.initial)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, **kwargs):
        return self.adapter.call({"db": "data/test.db", **kwargs})

    def count(self, table: str = "items") -> int:
        out = json.loads(self.call(op="query", sql=f"SELECT COUNT(*) FROM {table}"))
        return int(out["rows"][0][0])

    def test_execute_and_executemany_commit(self) -> None:
        created = json.loads(self.call(op="execute", sql="CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT UNIQUE)"))
        self.assertEqual(created["op"], "execute")
        one = json.loads(self.call(op="execute", sql="INSERT INTO tags (name) VALUES (?)", params=["alpha"]))
        self.assertEqual(one["row_count"], 1)
        many = json.loads(self.call(op="executemany", sql="INSERT INTO tags (name) VALUES (?)", params=[["beta"], ["gamma"]]))
        self.assertEqual(many["row_count"], 2)
        self.assertEqual(many["rows_submitted"], 2)
        self.assertEqual(self.count("tags"), 3)
        self.assertEqual(json.loads(self.call(op="query", sql="SELECT COUNT(*) FROM items"))["rows"], [[2]])

    def test_unique_violation_rolls_back(self) -> None:
        self.call(op="execute", sql="CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
        self.call(op="execute", sql="INSERT INTO tags (name) VALUES (?)", params=["alpha"])
        with self.assertRaises(sqlite3.IntegrityError):
            self.call(op="execute", sql="INSERT INTO tags (name) VALUES (?)", params=["alpha"])
        self.assertEqual(self.count("tags"), 1)

    def test_reset_restores_initial_database(self) -> None:
        self.call(op="execute", sql="CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT)")
        self.call(op="execute", sql="INSERT INTO tags (name) VALUES (?)", params=["alpha"])
        self.assertEqual(self.count("tags"), 1)
        result = self.adapter.reset()
        self.assertTrue(result["ok"])
        self.assertEqual(result["copied"], ["data/test.db"])
        tables = json.loads(self.call(op="tables"))["tables"]
        self.assertEqual(tables, ["items"])
        self.assertEqual(self.count("items"), 2)

    def test_rejects_non_write_heads_and_attach(self) -> None:
        for sql in [
            "SELECT 1",
            "WITH x AS (SELECT 1) INSERT INTO items (region) SELECT 'x'",
            "PRAGMA table_info(items)",
            "ATTACH DATABASE 'other.db' AS other",
        ]:
            with self.assertRaises(ValueError, msg=sql):
                self.call(op="execute", sql=sql)
        with self.assertRaises(ValueError):
            self.call(op="executemany", sql="CREATE TABLE nope (id INTEGER)", params=[])
        with self.assertRaises(ValueError):
            self.call(op="executemany", sql="INSERT INTO items (region) VALUES (?)", params=[[1], "bad"])

    def test_rejects_bad_db_paths(self) -> None:
        with self.assertRaises(ValueError):
            self.adapter.call({"op": "execute", "db": str(self.workspace / "data" / "test.db"), "sql": "CREATE TABLE x (id INTEGER)"})
        with self.assertRaises(ValueError):
            self.adapter.call({"op": "execute", "db": "../outside.db", "sql": "CREATE TABLE x (id INTEGER)"})
        with self.assertRaises(FileNotFoundError):
            self.adapter.call({"op": "execute", "db": "data/missing.db", "sql": "CREATE TABLE x (id INTEGER)"})

    def test_runtime_policy_footprint_and_registry(self) -> None:
        registry = build_registry(self.workspace, self.initial, ["fs", "sqlite.local"])
        runtime = ToolRuntime(
            self.workspace,
            ["fs", "sqlite.local"],
            self.initial,
            registry=registry,
            sampling={"hz": 50},
        )
        result = runtime.call("sqlite.local", {"op": "query", "db": "data/test.db", "sql": "SELECT COUNT(*) FROM items"})
        self.assertEqual(result.status, "ok")
        self.assertIsNotNone(result.client_footprint)
        self.assertGreater(result.client_footprint["sampling_hz"], 0)
        self.assertEqual(result.client_footprint["sampling_hz"], 50)
        self.assertTrue(result.meta["authoritative"])
        self.assertIn("sqlite.local", runtime.tool_versions())
        before = runtime.snapshot()
        self.assertGreaterEqual(before["files"], 1)


if __name__ == "__main__":
    unittest.main()
