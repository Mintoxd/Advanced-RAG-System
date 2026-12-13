import unittest

from src.evaluation.benchmark_validation import validate_source_inventory


EXPECTED = {"alpha.pdf", "beta.pdf"}


def documents(*filenames):
    return [
        {"content": "text", "metadata": {"filename": filename}}
        for filename in filenames
    ]


class BenchmarkValidationTests(unittest.TestCase):
    def test_validates_complete_source_inventory(self):
        inventory = validate_source_inventory(
            documents("alpha.pdf", "beta.pdf", "alpha.pdf"),
            EXPECTED
        )

        self.assertEqual(inventory["document_count"], 3)
        self.assertEqual(inventory["filenames"], ["alpha.pdf", "beta.pdf"])
        self.assertEqual(inventory["missing_sources"], [])
        self.assertEqual(inventory["unexpected_sources"], [])

    def test_reports_missing_expected_sources(self):
        with self.assertRaisesRegex(ValueError, "beta.pdf"):
            validate_source_inventory(documents("alpha.pdf"), EXPECTED)

    def test_reports_unexpected_sources(self):
        with self.assertRaisesRegex(ValueError, "extra.pdf"):
            validate_source_inventory(
                documents("alpha.pdf", "beta.pdf", "extra.pdf"),
                EXPECTED
            )

    def test_rejects_empty_collection(self):
        with self.assertRaisesRegex(ValueError, "no documents"):
            validate_source_inventory([], EXPECTED)


if __name__ == "__main__":
    unittest.main()
