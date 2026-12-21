import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_core import WorkItem
from tools import DevWorkflowTools


CASE = dict(page="Example", test_case="Shows new copy", expected="New", actual="New", passed=True)


class AssessmentReportTests(unittest.TestCase):
    def assess(self, raw, *, changed=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.txt").write_text("sample\n", encoding="utf-8")
            tools = DevWorkflowTools.__new__(DevWorkflowTools)
            tools._clone_dir = tmp
            tools._current_item = WorkItem("EXAMPLE-1", "Update an example", "Update a sample file.")
            tools._changed_files = ["example.txt"] if changed else []
            tools._llm = SimpleNamespace(available=True, complete=lambda *_args, **_kwargs: raw)
            tools._jira_base_url = ""
            tools.timeline = []
            with patch("tools.tempfile.gettempdir", return_value=tmp):
                result = tools.run_tests()
            html = (root / "test-report-EXAMPLE-1.html").read_text(encoding="utf-8")
            return result, tools.timeline[-1], tools._test_summary_md, html

    def test_unavailable_assessment_is_never_a_pass(self):
        for raw, changed in (
            ("", True),
            ("not JSON", True),
            ("[]", True),
            ("[]", False),
            (json.dumps(CASE), True),
            (json.dumps([{**CASE, "passed": "false"}]), True),
            (json.dumps([CASE, {}]), True),
        ):
            with self.subTest(raw=raw, changed=changed):
                result, timeline, markdown, html = self.assess(raw, changed=changed)
                self.assertFalse(result.ok)
                for text in (result.message, timeline, markdown, html):
                    self.assertIn("Assessment unavailable", text)
                    self.assertNotIn("tests passed", text)

    def test_valid_pass_and_failure_remain_distinct(self):
        for verdict in (True, False):
            with self.subTest(verdict=verdict):
                result, timeline, markdown, html = self.assess(json.dumps([{**CASE, "passed": verdict}]))
                self.assertEqual(result.ok, verdict)
                self.assertIn("PASS" if verdict else "FAIL", markdown)
                self.assertIn("PASS" if verdict else "FAIL", html)
                self.assertNotIn("Assessment unavailable", timeline)
