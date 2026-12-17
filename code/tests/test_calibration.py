"""S3 calibration helpers: summary math and self-contained SVG output."""

from __future__ import annotations

import importlib.util
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "calibrate_tools", ROOT / "scripts" / "calibrate_tools.py",
)
assert spec is not None and spec.loader is not None
calibrate_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate_tools)


def _sizes() -> list[dict]:
    return [
        {
            "size": 0, "tools_count": 0, "schema_chars": 0,
            "schema_tokens_est": 0,
            "runs": [
                {"prompt_tokens": 86, "cached_tokens": 0, "ttft_ms": 400.0},
                {"prompt_tokens": 86, "cached_tokens": 0, "ttft_ms": 300.0},
                {"prompt_tokens": 86, "cached_tokens": 0, "ttft_ms": 300.0},
            ],
        },
        {
            "size": 40, "tools_count": 40, "schema_chars": 11485,
            "schema_tokens_est": 2871,
            "runs": [
                {"prompt_tokens": 3098, "cached_tokens": 1024, "ttft_ms": 500.0},
                {"prompt_tokens": 3098, "cached_tokens": 2944, "ttft_ms": 350.0},
                {"prompt_tokens": 3098, "cached_tokens": 2944, "ttft_ms": 350.0},
            ],
        },
    ]


class CalibrationSummaryTest(unittest.TestCase):
    def test_summary_ratio_and_warm_cache(self) -> None:
        summary = calibrate_tools.summarize_sizes(_sizes())
        self.assertAlmostEqual(summary["size_40_to_0_prompt_tokens_ratio"], 36.023)
        self.assertTrue(summary["warm_cache_hit_all"])
        row40 = summary["rows"][1]
        self.assertEqual(row40["cold_cached_tokens"], 1024)
        self.assertEqual(row40["warm_cached_tokens"], 2944.0)
        self.assertEqual(row40["warm_ttft_ms"], 350.0)

    def test_svg_is_well_formed_and_contains_panels(self) -> None:
        report = {
            "model": "mock-model",
            "sizes": _sizes(),
            "summary": calibrate_tools.summarize_sizes(_sizes()),
        }
        path = ROOT / "runs" / "_calibration" / "_test_calibration.svg"
        try:
            written = calibrate_tools.render_calibration_svg(report, path)
            text = written.read_text(encoding="utf-8")
        finally:
            path.unlink(missing_ok=True)
        ET.fromstring(text)
        for label in ("每次请求的提示 token 数", "缓存命中的提示 token 数", "首 token 延迟（TTFT）"):
            self.assertIn(label, text)


if __name__ == "__main__":
    unittest.main()
