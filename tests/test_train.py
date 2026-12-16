import unittest

from train import calculate_metrics


class MetricsTests(unittest.TestCase):
    def test_accuracy_f1_and_confusion_matrix(self):
        result = calculate_metrics([0, 1, 1], [0, 0, 1], loss=0.25)

        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 15)
        self.assertAlmostEqual(result["weighted_f1"], 2 / 3)
        self.assertAlmostEqual(result["loss"], 0.25)
        self.assertEqual(len(result["per_class_f1"]), 10)
        self.assertEqual(len(result["confusion_matrix"]), 10)
        self.assertEqual(result["confusion_matrix"][1][0], 1)

    def test_perfect_predictions_have_perfect_scores(self):
        result = calculate_metrics([0, 1, 2], [0, 1, 2])

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 0.3)
        self.assertEqual(result["weighted_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
