"""Deterministic fixture for code-repair-002 (client/model field mismatch)."""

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

MODELS = """class User:
    def __init__(self, userId: str) -> None:
        self.userId = userId
"""

CLIENT = """from .models import User


def build_payload(user: User) -> dict:
    return {"user_id": user.userId}
"""

TEST = """from api.client import build_payload
from api.models import User


def test_payload_uses_user_id_camel_case():
    assert build_payload(User("u-001")) == {"userId": "u-001"}
"""

README = """# Payload client

The API expects the field name userId, not user_id.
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
    write(STAGING / "api" / "__init__.py", "")
    write(STAGING / "api" / "models.py", MODELS)
    write(STAGING / "api" / "client.py", CLIENT)
    write(STAGING / "tests" / "test_client.py", TEST)
    write(STAGING / "README.md", README)
    write(STAGING / ".gitignore", GITIGNORE)
    subprocess.run(["git", "init", "-b", "main"], cwd=STAGING, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.invalid"], cwd=STAGING, check=True)
    subprocess.run(["git", "config", "user.name", "Fixture Generator"], cwd=STAGING, check=True)
    subprocess.run(["git", "add", "-A"], cwd=STAGING, check=True)
    subprocess.run(["git", "commit", "-m", "initial payload client with snake_case bug"], cwd=STAGING, check=True, capture_output=True)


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
        "task_id": "code-repair-002",
        "family": "code_repair",
        "source": "synthetic",
        "license": "MIT",
        "state_scope": "episode_local",
        "min_resource_tier": "T0",
        "plan_track": True,
        "prompt": (
            "工作区是一个 Git 仓库。api/client.py 的 build_payload 返回的字段名与 API 约定不一致，"
            "tests/test_client.py 当前失败。请修复 build_payload，使测试通过；不要修改 tests/test_client.py、"
            "README.md 或 Git 历史。修复后把 build_payload(User(\"u-001\")) 的返回值以 JSON 对象写入 "
            "out/payload.json，内容必须完全等于 {\"userId\": \"u-001\"}。"
            "可以使用 pytest.local 运行 tests，使用 git.local 查看 status/diff/log。"
        ),
        "tools": ["filesystem.mcp", "git.local", "pytest.local"],
        "success_check": [
            {"type": "file_exists", "name": "test_file_present", "path": "tests/test_client.py"},
            {"type": "file_equals", "name": "test_file_unchanged", "path": "tests/test_client.py", "expected": TEST},
            {"type": "pytest", "name": "tests_pass", "path": "tests"},
            {"type": "file_exists", "name": "payload_file_present", "path": "out/payload.json"},
            {"type": "json_equals", "name": "payload_matches", "path": "out/payload.json", "expected": {"userId": "u-001"}},
        ],
        "budget": {"max_steps": 20, "max_tool_calls": 25, "max_tokens": 40000, "max_usd": 0.04},
        "initial_state": {"source": "tasks/code-repair-002/initial"},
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
    write(EXPECTED / "payload.json", json.dumps({"userId": "u-001"}) + "\n")
    write(ROOT / "task.json", json.dumps(build_task(), ensure_ascii=False, indent=2) + "\n")
    shutil.rmtree(STAGING, ignore_errors=True)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
