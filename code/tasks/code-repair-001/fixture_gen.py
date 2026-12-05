"""Deterministic fixture for code-repair-001 (negative addition bug)."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGING = ROOT / "_staging"
INITIAL = ROOT / "initial"
EXPECTED = ROOT / "expected"

CALC = """def add(a: int, b: int) -> int:
    if a >= 0 and b >= 0:
        return a + b
    return a - b
"""

TEST = """from calc import add


def test_positive():
    assert add(2, 3) == 5


def test_negative():
    assert add(-2, -3) == -5


def test_mixed():
    assert add(-2, 3) == 1
    assert add(2, -3) == -1
"""

README = """# Calculator

A tiny Python module used by the code-repair tasks.
"""

GITIGNORE = """__pycache__/
.pytest_cache/
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_repository() -> None:
    if STAGING.exists():
        shutil.rmtree(STAGING, ignore_errors=True)
    STAGING.mkdir(parents=True)
    write(STAGING / "calc.py", CALC)
    write(STAGING / "tests" / "test_calc.py", TEST)
    write(STAGING / "README.md", README)
    write(STAGING / ".gitignore", GITIGNORE)
    subprocess.run(["git", "init", "-b", "main"], cwd=STAGING, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.invalid"], cwd=STAGING, check=True)
    subprocess.run(["git", "config", "user.name", "Fixture Generator"], cwd=STAGING, check=True)
    subprocess.run(["git", "add", "-A"], cwd=STAGING, check=True)
    subprocess.run(["git", "commit", "-m", "initial calculator with failing negative tests"], cwd=STAGING, check=True, capture_output=True)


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
        "task_id": "code-repair-001",
        "family": "code_repair",
        "source": "synthetic",
        "license": "MIT",
        "state_scope": "episode_local",
        "min_resource_tier": "T0",
        "plan_track": True,
        "prompt": (
            "工作区是一个 Git 仓库。calc.py 的 add 函数对包含负数的输入返回了错误结果；"
            "tests/test_calc.py 已经存在并且当前失败。请修复 calc.py，使测试全部通过。"
            "不要修改 tests/test_calc.py、README.md 或 Git 历史。"
            "可以使用 pytest.local 运行 tests，使用 git.local 查看 status/diff/log。"
        ),
        "tools": ["filesystem.mcp", "git.local", "pytest.local"],
        "success_check": [
            {"type": "file_exists", "name": "test_file_present", "path": "tests/test_calc.py"},
            {"type": "file_equals", "name": "test_file_unchanged", "path": "tests/test_calc.py", "expected": TEST},
            {"type": "pytest", "name": "tests_pass", "path": "tests"},
        ],
        "budget": {"max_steps": 15, "max_tool_calls": 20, "max_tokens": 30000, "max_usd": 0.03},
        "initial_state": {"source": "tasks/code-repair-001/initial"},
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
    write(EXPECTED / "test_calc.py", TEST)
    write(ROOT / "task.json", json.dumps(build_task(), ensure_ascii=False, indent=2) + "\n")
    shutil.rmtree(STAGING, ignore_errors=True)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
