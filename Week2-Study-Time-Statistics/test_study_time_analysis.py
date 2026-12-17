import unittest
import numpy as np
from study_time_analysis import safe_correlation, gradient_descent

class StudyTimeTests(unittest.TestCase):
    def test_mean_and_median(self):
        values = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5], dtype=float)
        self.assertAlmostEqual(float(np.mean(values)), 2.8125)
        self.assertAlmostEqual(float(np.median(values)), 2.75)

    def test_sample_and_population_variance_differ(self):
        values = np.array([1, 2, 3, 4], dtype=float)
        self.assertAlmostEqual(float(np.var(values, ddof=0)), 1.25)
        self.assertAlmostEqual(float(np.var(values, ddof=1)), 1.6666666667, places=6)

    def test_constant_vector_correlation_is_handled(self):
        self.assertIsNone(safe_correlation(np.ones(8), np.arange(8, dtype=float)))

    def test_gradient_descent_reduces_loss(self):
        x = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5], dtype=float)
        y = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)
        _, _, losses, final_loss = gradient_descent(x, y, 0.1)
        self.assertLess(final_loss, losses[0])

if __name__ == "__main__":
    unittest.main(verbosity=2)
