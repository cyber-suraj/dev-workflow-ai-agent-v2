import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_core import WorkItem, decide_next_action
from engine import Workflow
from tools import ToolResult


class StubLLM:
    def __init__(self, available: bool, response: str = "") -> None:
        self.available = available
        self.response = response
        self.prompt = ""
        self.max_tokens = 0

    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        self.prompt = prompt
        self.max_tokens = max_tokens
        return self.response


class AgentCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.item = WorkItem("DEMO-1", "Add a task endpoint", "Update task completion state.")

    def test_fallback_starts_workflow_and_stays_at_done(self) -> None:
        llm = StubLLM(available=False)

        first = decide_next_action(llm, self.item, [])
        final = decide_next_action(llm, self.item, ["done"] * 100)

        self.assertEqual(first.action, "analyze_story")
        self.assertEqual(final.action, "done")

    def test_model_receives_recent_history_and_full_step_count(self) -> None:
        llm = StubLLM(True, '{"action":"create_pr","reason":"Changes are ready."}')
        history = [f"step-{number}" for number in range(15)]

        decision = decide_next_action(llm, self.item, history)
        prompt = json.loads(llm.prompt)

        self.assertEqual(decision.action, "create_pr")
        self.assertEqual(prompt["completed_actions"], history[-12:])
        self.assertEqual(prompt["total_steps_done"], 15)
        self.assertEqual(llm.max_tokens, 2000)

    def test_empty_model_response_recovers_from_review_state(self) -> None:
        llm = StubLLM(True)

        decision = decide_next_action(llm, self.item, ["wait_for_review:changes_requested"])

        self.assertEqual(decision.action, "address_review_comments")


    def test_empty_model_response_recovers_each_delivery_stage(self) -> None:
        initial = [
            "analyze_story", "create_feature_branch", "apply_code_change",
            "run_tests", "commit_and_push", "create_pr",
        ]
        steps = ["analyze_story", "create_feature_branch", "apply_code_change",
                 "run_tests", "commit_and_push", "create_pr", "wait_for_review"]
        for length, expected in enumerate(steps):
            with self.subTest(history=initial[:length]):
                decision = decide_next_action(StubLLM(True), self.item, initial[:length])
                self.assertEqual(decision.action, expected)

    def test_empty_model_response_recovers_review_revisions(self) -> None:
        initial = ["analyze_story", "create_feature_branch", "apply_code_change",
                   "run_tests", "commit_and_push", "create_pr"]
        revision = initial + ["wait_for_review:changes_requested", "address_review_comments",
                              "run_tests", "commit_and_push"]
        cases = [
            (initial + ["wait_for_review:changes_requested"], "address_review_comments"),
            (revision[:-2], "run_tests"),
            (revision[:-1], "commit_and_push"),
            (revision, "wait_for_review"),
            (revision + ["wait_for_review:approved"], "merge_pr"),
            (revision + ["wait_for_review:approved", "merge_pr"], "deploy"),
            (revision + ["wait_for_review:approved", "merge_pr", "deploy"], "done"),
            (revision + ["wait_for_review:changes_requested", "address_review_comments",
                         "run_tests", "commit_and_push"], "wait_for_review"),
        ]
        for history, expected in cases:
            with self.subTest(history=history):
                decision = decide_next_action(StubLLM(True), self.item, history)
                self.assertEqual(decision.action, expected)

    def test_empty_model_response_fails_unknown_or_unconfirmed_state(self) -> None:
        for history in (["unrecognized"], ["wait_for_review"], ["merge_pr"], ["deploy"]):
            with self.subTest(history=history):
                with self.assertRaisesRegex(ValueError, "Cannot recover.*empty"):
                    decide_next_action(StubLLM(True), self.item, history)

    def test_whitespace_model_response_is_empty(self) -> None:
        decision = decide_next_action(StubLLM(True, "  \n "), self.item, [])
        self.assertEqual(decision.action, "analyze_story")


    def run_empty_workflow(self, review_results):
        llm = StubLLM(True)
        llm.provider, llm.model = "mock", "mock"
        tools = Mock()
        tools.timeline = []
        tools.get_work_item.return_value = self.item
        actions = ("analyze_story", "create_feature_branch", "apply_code_change",
                   "run_tests", "commit_and_push", "create_pr", "address_review_comments",
                   "merge_pr", "deploy")
        for action in actions:
            getattr(tools, action).return_value = ToolResult(True, action)
        tools.wait_for_review.side_effect = review_results
        events = []
        with patch("engine.LLMClient", return_value=llm), patch("engine.DevWorkflowTools", return_value=tools):
            result = Workflow({}, self.item.key, events.append).run()
        return result, tools, events

    def test_empty_responses_run_full_workflow_with_real_review_gate_mocked(self) -> None:
        result, tools, events = self.run_empty_workflow([
            ToolResult(False, "CHANGES_REQUESTED: adjust test"),
            ToolResult(True, "APPROVED"),
        ])
        self.assertEqual(result, "success")
        self.assertEqual([call[0] for call in tools.method_calls], [
            "get_work_item", "analyze_story", "create_feature_branch",
            "apply_code_change", "run_tests", "commit_and_push", "create_pr",
            "wait_for_review", "address_review_comments", "run_tests",
            "commit_and_push", "wait_for_review", "merge_pr", "deploy",
        ])
        self.assertEqual(events[-1]["status"], "success")

    def test_empty_responses_cannot_skip_failed_review(self) -> None:
        result, tools, events = self.run_empty_workflow([
            ToolResult(False, "Review timed out"),
        ])
        self.assertEqual(result, "failed")
        tools.create_pr.assert_called_once()
        tools.wait_for_review.assert_called_once()
        tools.merge_pr.assert_not_called()
        tools.deploy.assert_not_called()
        self.assertEqual(events[-1]["status"], "failed")
        self.assertIn("Review timed out", events[-1]["message"])


if __name__ == "__main__":
    unittest.main()