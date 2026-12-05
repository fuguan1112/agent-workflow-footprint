"""Tool-name compatibility between internal manifests and chat-completions APIs."""

from __future__ import annotations

import unittest

from runner.agent import OpenAIAgent, safe_tool_name


def _tool(name: str) -> dict:
    return {
        "name": name,
        "description": "probe",
        "input_schema": {
            "type": "object",
            "properties": {"op": {"type": "string"}},
            "required": ["op"],
        },
    }


class SafeToolNameTests(unittest.TestCase):
    def test_safe_name_matches_provider_pattern(self) -> None:
        self.assertEqual(safe_tool_name("sqlite.mcp"), "sqlite_mcp")
        self.assertEqual(safe_tool_name("filesystem.mcp"), "filesystem_mcp")
        self.assertEqual(safe_tool_name("a b/c"), "a_b_c")
        self.assertLessEqual(len(safe_tool_name("x" * 100)), 64)

    def test_schemas_use_safe_names_and_calls_map_back(self) -> None:
        agent = OpenAIAgent(
            {"model": "deepseek-flash", "base_url": "https://example.invalid"},
            [_tool("sqlite.mcp"), _tool("filesystem.mcp")],
        )
        schemas = agent._schemas()
        self.assertEqual(
            [item["function"]["name"] for item in schemas],
            ["sqlite_mcp", "filesystem_mcp"],
        )
        action = agent._action_from_call(
            {"id": "call-1", "function": {"name": "sqlite_mcp", "arguments": "{\"op\": \"tables\"}"}},
            first=True,
            latency_ms=1.0,
            usage={},
        )
        self.assertEqual(action.tool, "sqlite.mcp")
        self.assertEqual(action.args, {"op": "tables"})

    def test_colliding_safe_names_get_suffixes_and_map_back(self) -> None:
        agent = OpenAIAgent(
            {"model": "deepseek-flash", "base_url": "https://example.invalid"},
            [_tool("a.b"), _tool("a/b")],
        )
        names = [item["function"]["name"] for item in agent._schemas()]
        self.assertEqual(names, ["a_b", "a_b_2"])
        action = agent._action_from_call(
            {"id": "call-2", "function": {"name": "a_b_2", "arguments": "{}"}},
            first=True,
            latency_ms=1.0,
            usage={},
        )
        self.assertEqual(action.tool, "a/b")


if __name__ == "__main__":
    unittest.main()
