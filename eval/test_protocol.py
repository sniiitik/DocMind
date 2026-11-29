import unittest

from run import match_answer, required_docs


class ProtocolTests(unittest.TestCase):
    def test_citations_and_thousands_separators_are_formatting(self):
        result = match_answer("Revenue was $1,200 million. [S2]", "Revenue was $1200 million")
        self.assertTrue(result["exact_match"])

    def test_near_match_rejects_wrong_number_despite_high_text_overlap(self):
        self.assertFalse(match_answer("The company reported total revenue of 21 million dollars", "The company reported total revenue of 20 million dollars")["near_match"])

    def test_near_match_rejects_negation(self):
        self.assertFalse(match_answer("The company did not have a healthy liquidity profile", "The company did have a healthy liquidity profile")["near_match"])

    def test_reordered_text_can_match(self):
        self.assertTrue(match_answer("Lower marketing expenses and higher sales", "Higher sales and lower marketing expenses")["near_match"])

    def test_evidence_documents_are_included(self):
        self.assertEqual(required_docs({"doc_name": "A", "evidence": [{"doc_name": "B"}]}), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
