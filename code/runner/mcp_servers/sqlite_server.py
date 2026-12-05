"""Stdio server exposing the writable local SQLite adapter as sqlite.mcp."""

from __future__ import annotations

import argparse
from pathlib import Path

from runner.mcp_servers.common import serve
from runner.tools import SQLITE_WRITE_MANIFEST, WritableSqliteAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--initial-source", default=None)
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    initial = Path(args.initial_source).resolve() if args.initial_source else None
    adapter = WritableSqliteAdapter(workspace, initial)
    serve(
        adapter,
        server_name="sqlite.mcp",
        tool_name="sqlite",
        description=str(SQLITE_WRITE_MANIFEST["description"]),
        input_schema=dict(SQLITE_WRITE_MANIFEST["input_schema"]),
    )


if __name__ == "__main__":
    main()
