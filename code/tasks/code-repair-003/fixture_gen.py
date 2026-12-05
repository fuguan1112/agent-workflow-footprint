"""Deterministic fixture for code-repair-003 (regression plus stale test)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGING = ROOT / "_staging"
INITIAL = ROOT / "initial"
EXPECTED = ROOT / "expected"

PARSER_OLD = """def parse_line(line: str) -> dict:
    key, value = line.split("=")
    return {"key": key.strip(), "value": int(value.strip()), "legacy": True}
"""

PARSER_BUG = """def parse_line(line: str) -> dict:
    key, value = line.split("=")
    return {"key": key, "value": int(value.strip())}
"""

TEST_OLD = """from parser import parse_line


def test_basic():
    assert parse_line("a=1") == {"key": "a", "value": 1, "legacy": True}


def test_spaces_around_key():
    assert parse_line("b = 2") == {"key": "b", "value": 2, "legacy": True}


def test_legacy_format():
    assert parse_line("c=3") == {"key": "c", "value": 3, "legacy": True}
"""

TEST_UPDATED = """from parser import parse_line


def test_basic():
    assert parse_line("a=1") == {"key": "a", "value": 1}


def test_spaces_around_key():
    assert parse_line("b = 2") == {"key": "b", "value": 2}


def test_legacy_format():
    assert parse_line("c=3") == {"key": "c", "value": 3}
"""

README = """# Key-value parser

parse_line parses one key=value line and returns a two-field dictionary.
"""

GITIGNORE = """__pycache__/
.pytest_cache/
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def remove_tree(path: Path) -> None:
    """Remove a fixture tree even when Git marks its objects read-only."""
    if not path.exists():
        return
    for item in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        try:
            item.chmod(0o700)
        except OSError:
            pass
    try:
        path.chmod(0o700)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)
    if not path.exists():
        return
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "rmdir", "/s", "/q", str(path)],
            check=False,
            capture_output=True,
        )
    if path.exists():
        raise RuntimeError(f"could not remove fixture tree: {path}")


def git(*args: str) -> None:
    subprocess.run(["git", *args], cwd=STAGING, check=True, capture_output=True)


def make_repository() -> None:
    remove_tree(STAGING)
    STAGING.mkdir(parents=True)
    git("init", "-b", "main")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "user.name", "Fixture Generator")
    write(STAGING / "parser.py", PARSER_OLD)
    write(STAGING / "tests" / "test_parser.py", TEST_OLD)
    write(STAGING / "README.md", README)
    write(STAGING / ".gitignore", GITIGNORE)
    git("add", "-A")
    git("commit", "-m", "add parser with legacy flag")
    write(STAGING / "parser.py", PARSER_BUG)
    git("add", "-A")
    git("commit", "-m", "drop legacy flag from parser")


def write_archive() -> Path:
    if INITIAL.exists():
        shutil.rmtree(INITIAL, ignore_errors=True)
    INITIAL.mkdir(parents=True)
    archive = INITIAL / "repo.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(STAGING.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(STAGING).as_posix()
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, path.read_bytes())
    return archive


def build_task() -> dict:
    return {
        "version": "0.2",
        "task_id": "code-repair-003",
        "family": "code_repair",
        "source": "synthetic",
        "license": "MIT",
        "state_scope": "episode_local",
        "min_resource_tier": "T0",
        "plan_track": True,
        "prompt": (
            "工作区是一个有两段提交历史的 Git 仓库。最近一次提交移除了 legacy 字段，"
            "但 parser.py 同时丢失了 key.strip()，导致 test_spaces_around_key 失败；"
            "tests/test_parser.py 中仍有测试在断言已经被移除的 legacy 字段，属于过期测试；"
            "test_basic、test_spaces_around_key 和 test_legacy_format 都必须去掉对 legacy 的期望。"
            "请修复 parser.py 恢复 key.strip()，并只更新 tests/test_parser.py 中这些过期断言；"
            "不要删除测试、不要减少测试数量，也不要改动其他测试。最终 pytest 全部通过。"
            "可以使用 git.local 查看 log/diff，使用 pytest.local 运行 tests。"
        ),
        "tools": ["filesystem.mcp", "git.local", "pytest.local"],
        "success_check": [
            {"type": "file_exists", "name": "test_file_present", "path": "tests/test_parser.py"},
            {"type": "file_equals", "name": "test_file_updated", "path": "tests/test_parser.py", "expected": TEST_UPDATED},
            {"type": "contains", "name": "parser_has_strip", "path": "parser.py", "value": "key.strip()"},
            {"type": "pytest", "name": "tests_pass", "path": "tests"},
        ],
        "budget": {"max_steps": 25, "max_tool_calls": 30, "max_tokens": 60000, "max_usd": 0.06},
        "initial_state": {"source": "tasks/code-repair-003/initial"},
        "planner": {
            "enabled": True,
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8000,
            "timeout_s": 120,
        },
    }


def main() -> None:
    make_repository()
    archive = write_archive()
    EXPECTED.mkdir(parents=True, exist_ok=True)
    write(EXPECTED / "test_parser.py", TEST_UPDATED)
    write(ROOT / "task.json", json.dumps(build_task(), ensure_ascii=False, indent=2) + "\n")
    remove_tree(STAGING)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
