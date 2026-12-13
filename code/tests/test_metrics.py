"""Tests for run-level network RTT aggregation."""

from __future__ import annotations

import unittest

from runner.metrics import network_rtt_stats


class NetworkRttStatsTests(unittest.TestCase):
    def test_no_remote_events_returns_none(self) -> None:
        self.assertIsNone(network_rtt_stats([]))
        self.assertIsNone(network_rtt_stats([
            {"type": "tool_call", "remote_tool": False, "network_rtt_ms": 12.0},
        ]))

    def test_collects_every_http_attempt(self) -> None:
        events = [
            {
                "type": "tool_call",
                "remote_tool": True,
                "http_attempts": [
                    {"attempt": 1, "network_rtt_ms": 1.0},
                    {"attempt": 2, "network_rtt_ms": 3.0},
                ],
            },
            {"type": "tool_call", "remote_tool": False, "network_rtt_ms": 99.0},
        ]
        stats = network_rtt_stats(events)
        assert stats is not None
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["p50"], 2.0)
        self.assertEqual(stats["p90"], 2.8)
        self.assertEqual(stats["max"], 3.0)
        self.assertEqual(stats["source"], "remote_http_attempts")

    def test_falls_back_to_event_rtt(self) -> None:
        stats = network_rtt_stats([
            {"type": "tool_call", "remote_tool": True, "network_rtt_ms": 5.0},
        ])
        assert stats is not None
        self.assertEqual(stats["count"], 1)
        self.assertEqual(stats["p50"], 5.0)


if __name__ == "__main__":
    unittest.main()
