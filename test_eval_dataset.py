"""评测集完整性测试：防止 dataset.json 出现重复 id、越界页码或不一致字段。"""

import json
import unittest
from pathlib import Path

DATASET = Path(__file__).resolve().parent / "eval" / "dataset.json"


class EvalDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(DATASET.read_text(encoding="utf-8"))

    def test_case_count_is_within_plan_range(self):
        self.assertGreaterEqual(len(self.cases), 40)
        self.assertLessEqual(len(self.cases), 50)

    def test_ids_are_unique(self):
        ids = [case["id"] for case in self.cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_expected_sources_reference_existing_pages(self):
        for case in self.cases:
            page_counts = {
                document["id"]: len(document["pages"]) for document in case["documents"]
            }
            for source in case["expected_sources"]:
                self.assertIn(source["document_id"], page_counts, case["id"])
                self.assertGreaterEqual(source["page"], 1, case["id"])
                self.assertLessEqual(
                    source["page"], page_counts[source["document_id"]], case["id"]
                )

    def test_answerable_cases_have_terms_and_unanswerable_have_none(self):
        for case in self.cases:
            if case["answerable"]:
                self.assertTrue(case["expected_terms"], case["id"])
                self.assertTrue(case["expected_sources"], case["id"])
            else:
                self.assertEqual(case["expected_sources"], [], case["id"])
                self.assertEqual(case["expected_terms"], [], case["id"])

    def test_language_values(self):
        for case in self.cases:
            self.assertIn(case["language"], {"zh", "en"}, case["id"])

    def test_each_case_has_at_least_one_document_with_pages(self):
        for case in self.cases:
            self.assertTrue(case["documents"], case["id"])
            for document in case["documents"]:
                self.assertTrue(document["pages"], case["id"])


if __name__ == "__main__":
    unittest.main()
