import unittest

from runner.alignment import classify_outcome, compute_alignment


PLAN = {
    "steps": [
        {"id": "s1", "action": "list the workspace", "tool": "fs", "args": {"op": "list", "path": "."}},
        {"id": "s2", "action": "write the result", "tool": "fs", "args": {"op": "write", "path": "out.txt", "content": "done"}},
    ],
    "edges": [["s1", "s2"]],
}


def tool_event(node_id, tool, args, parent_id=None):
    return {"type": "tool_call", "node_id": node_id, "tool": tool, "args": args, "parent_id": parent_id}


class PlanOutcomeTest(unittest.TestCase):
    def test_aligned_plan_is_followed_and_joint_success(self):
        events = [
            tool_event("n1", "fs", {"op": "list", "path": "."}),
            tool_event("n2", "fs", {"op": "write", "path": "out.txt", "content": "done"}, "n1"),
        ]
        alignment = compute_alignment(PLAN, events)
        self.assertEqual(alignment["plan_relation"], "aligned")
        self.assertTrue(alignment["plan_followed"])
        self.assertEqual(alignment["unplanned_tool_calls"], 0)
        self.assertEqual(alignment["unmatched_plan_steps"], 0)
        self.assertIsNone(alignment["first_divergence_node"])
        outcome = classify_outcome("pass", True, alignment)
        self.assertEqual(outcome["joint_outcome"], "success_and_followed")
        self.assertTrue(outcome["strict_task_and_plan_success"])

    def test_extra_tool_call_is_diverged(self):
        events = [
            tool_event("n1", "fs", {"op": "list", "path": "."}),
            tool_event("n2", "fs", {"op": "write", "path": "out.txt", "content": "done"}, "n1"),
            tool_event("n3", "sqlite", {"op": "query", "db": "data.db", "sql": "SELECT 1"}, "n2"),
        ]
        alignment = compute_alignment(PLAN, events)
        self.assertEqual(alignment["plan_relation"], "diverged")
        self.assertFalse(alignment["plan_followed"])
        self.assertEqual(alignment["unplanned_tool_calls"], 1)
        self.assertEqual(alignment["first_divergence_node"], "n3")
        outcome = classify_outcome("pass", True, alignment)
        self.assertEqual(outcome["joint_outcome"], "success_but_diverged")
        self.assertFalse(outcome["strict_task_and_plan_success"])

    def test_order_violation_is_diverged(self):
        events = [
            tool_event("n2", "fs", {"op": "write", "path": "out.txt", "content": "done"}),
            tool_event("n1", "fs", {"op": "list", "path": "."}, "n2"),
        ]
        alignment = compute_alignment(PLAN, events)
        self.assertEqual(alignment["order_violations"], 1)
        self.assertFalse(alignment["plan_followed"])
        self.assertEqual(alignment["first_divergence_node"], "n2")

    def test_failed_task_with_followed_plan(self):
        events = [
            tool_event("n1", "fs", {"op": "list", "path": "."}),
            tool_event("n2", "fs", {"op": "write", "path": "out.txt", "content": "done"}, "n1"),
        ]
        alignment = compute_alignment(PLAN, events)
        outcome = classify_outcome("fail", True, alignment)
        self.assertEqual(outcome["joint_outcome"], "failure_and_followed")
        self.assertFalse(outcome["strict_task_and_plan_success"])

    def test_missing_plan_is_not_applicable(self):
        alignment = compute_alignment(None, [tool_event("n1", "fs", {"op": "list", "path": "."})])
        self.assertEqual(alignment["status"], "no_plan")
        self.assertEqual(alignment["plan_relation"], "not_applicable")
        self.assertIsNone(alignment["plan_followed"])
        outcome = classify_outcome("pass", False, alignment)
        self.assertEqual(outcome["joint_outcome"], "no_plan")
        self.assertFalse(outcome["strict_task_and_plan_success"])

    def test_plan_without_tool_steps_is_not_applicable(self):
        alignment = compute_alignment({"steps": ["only prose"]}, [])
        self.assertEqual(alignment["plan_relation"], "not_applicable")
        self.assertIsNone(alignment["plan_followed"])
        self.assertEqual(alignment["planned_tool_steps"], 0)


if __name__ == "__main__":
    unittest.main()
