import unittest
import pandas as pd
from expense_analysis import clean_data, category_totals

class ExpenseAnalysisTests(unittest.TestCase):
    def test_normal_case_removes_duplicate_and_fills_missing_values(self):
        sample = pd.DataFrame([
            {"Date":"2026-01-01", "Category":"Food", "Amount":100, "Description":"Meal"},
            {"Date":"2026-01-01", "Category":"Food", "Amount":100, "Description":"Meal"},
            {"Date":"2026-01-02", "Category":None, "Amount":200, "Description":"Other"},
            {"Date":"2026-01-03", "Category":"Travel", "Amount":None, "Description":"Fare"},
        ])
        result = clean_data(sample)
        self.assertEqual(len(result), 3)
        self.assertFalse(result.isnull().any().any())
        self.assertIn("Unknown", result["Category"].tolist())

    def test_boundary_empty_dataset(self):
        sample = pd.DataFrame(columns=["Date", "Category", "Amount", "Description"])
        result = clean_data(sample)
        self.assertEqual(len(result), 0)
        self.assertEqual(len(category_totals(result)), 0)

    def test_invalid_negative_amount_is_handled(self):
        sample = pd.DataFrame([
            {"Date":"2026-02-01", "Category":"Food", "Amount":100, "Description":"Meal"},
            {"Date":"2026-02-02", "Category":"Food", "Amount":-50, "Description":"Invalid"},
        ])
        result = clean_data(sample)
        self.assertTrue((result["Amount"] >= 0).all())

    def test_missing_required_column_raises_error(self):
        sample = pd.DataFrame([{"Date":"2026-01-01", "Category":"Food", "Amount":50}])
        with self.assertRaises(ValueError):
            clean_data(sample)

if __name__ == "__main__":
    unittest.main()
