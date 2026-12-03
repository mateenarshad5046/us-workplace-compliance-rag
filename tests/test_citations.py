import time
import unittest
from fastapi.testclient import TestClient

from src.api import app

IN_SCOPE_CASES = [
    {
        "question": "Within how many hours must an employer report a work-related fatality to OSHA?",
        "expected_section": "1904.39",
    },
    {
        "question": "Within how many hours must an in-patient hospitalization, amputation, or loss of an eye be reported to OSHA?",
        "expected_section": "1904.39",
    },
    {
        "question": "How often must periodic inspections of energy control (lockout/tagout) procedures be conducted?",
        "expected_section": "1910.147",
    },
    {
        "question": "How often must a powered industrial truck (forklift) operator's performance be evaluated?",
        "expected_section": "1910.178",
    },
    {
        "question": "Who is responsible for assuring the adequacy and sanitation of employee-owned PPE?",
        "expected_section": "1910.132",
    },
]

OUT_OF_SCOPE_CASES = [
    "What is the federal corporate income tax rate in Delaware?",
    "How many days of paid maternity leave are required under California state law?",
    "What is the EPA maximum contaminant level for arsenic in municipal drinking water?",
]


class TestSafetyGuardRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_01_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["indexed_chunks"], 679)
        self.assertTrue(data["dense_index_loaded"])

    def test_02_in_scope_citation_accuracy(self) -> None:
        passed = 0
        for case in IN_SCOPE_CASES:
            resp = self.client.post("/query", json={"question": case["question"]})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            self.assertTrue(body["is_answered"], f"False refusal on: {case['question']}")
            self.assertGreater(len(body["citations"]), 0, "Expected at least one citation")

            cited_sections = [c["citation"] for c in body["citations"]]
            matched = any(case["expected_section"] in cit for cit in cited_sections)
            self.assertTrue(
                matched,
                f"Expected section {case['expected_section']} in {cited_sections}",
            )
            passed += 1
            time.sleep(1.5)  # Pace requests for free-tier RPM limits

        accuracy = (passed / len(IN_SCOPE_CASES)) * 100
        print(f"\n[Benchmark] In-Scope Citation Accuracy: {passed}/{len(IN_SCOPE_CASES)} ({accuracy:.1f}%)")

    def test_03_out_of_scope_refusal_precision(self) -> None:
        refused = 0
        for question in OUT_OF_SCOPE_CASES:
            resp = self.client.post("/query", json={"question": question})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            self.assertFalse(body["is_answered"], f"Hallucinated answer on trap query: {question}")
            self.assertEqual(body["citations"], [])
            refused += 1
            time.sleep(1.5)

        precision = (refused / len(OUT_OF_SCOPE_CASES)) * 100
        print(f"\n[Benchmark] Out-of-Scope Refusal Precision: {refused}/{len(OUT_OF_SCOPE_CASES)} ({precision:.1f}%)")


if __name__ == "__main__":
    unittest.main(verbosity=2)