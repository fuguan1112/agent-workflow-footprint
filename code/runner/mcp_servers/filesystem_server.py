"""Stdio server exposing the local filesystem adapter as filesystem.mcp."""

from __future__ import annotations

import argparse
from pathlib import Path

from runner.mcp_servers.common import serve
from runner.tools import FS_MANIFEST, FsAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--initial-source", default=None)
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    initial = Path(args.initial_source).resolve() if args.initial_source else None
    adapter = FsAdapter(workspace, initial)
    serve(
        adapter,
        server_name="filesystem.mcp",
        tool_name="filesystem",
        description=str(FS_MANIFEST["description"]),
        input_schema=dict(FS_MANIFEST["input_schema"]),
    )


if __name__ == "__main__":
    main()
