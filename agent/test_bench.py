"""Tests for the agent benchmark.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest agent.test_bench -v
"""
import os
import tempfile
import unittest
from pathlib import Path

from agent.bench import task_sheet
from agent.harness.evaluate import EVAL_DATE

BLANK = dict.fromkeys(task_sheet.COLUMNS)


class TaskSheetTest(unittest.TestCase):
    def setUp(self):
        os.environ["SARP_TODAY"] = EVAL_DATE
        self.addCleanup(os.environ.pop, "SARP_TODAY", None)

    def row(self, **values):
        return {**BLANK, "id": "t", "language": "English", "written_by": "A", "checked_by": "B", **values}

    def test_new_sheet_has_36_empty_rows_and_is_never_overwritten(self):
        path = Path(tempfile.mkdtemp()) / "tasks.xlsx"
        task_sheet.make(path)
        rows = task_sheet.read(path)
        self.assertEqual(len(rows), 36)
        self.assertEqual(task_sheet.problems_in(rows[0]), ["no message yet"])
        with self.assertRaises(SystemExit):
            task_sheet.make(path)

    def test_good_prediction_row_passes_and_wrong_label_is_caught(self):
        good = self.row(set="prediction", message="CGPA 3.4 out of 4, UK, September 2027 intake, budget 15 lakh taka, "
                                                  "research level Yes Medium. Will she continue?",
                        gpa=3.4, gpa_scale="4", country="UK", budget_amount=15, budget_unit="lakh_taka",
                        due_diligence="Yes Medium", intake="2027-09")
        self.assertEqual(task_sheet.problems_in(good), [])
        self.assertTrue(task_sheet.problems_in(good | {"gpa": 3.9}))
        self.assertTrue(task_sheet.problems_in(good | {"budget_band": "10-15K"}))

    def test_verdict_that_disagrees_with_the_rules_is_reported(self):
        row = self.row(set="eligibility", verdict="Likely eligible",
                       message="My student wants Malaysia but the bank statement has not completed 28 days.")
        self.assertIn("decide together", task_sheet.problems_in(row)[0])
        self.assertEqual(task_sheet.problems_in(row | {"verdict": "Not yet eligible"}), [])

    def test_a_second_person_must_check(self):
        row = self.row(set="past_cases", message="Have we helped students like this before?", checked_by="A")
        self.assertEqual(task_sheet.problems_in(row), ["written and checked by the same person"])


if __name__ == "__main__":
    unittest.main()
