"""Basic tests for the prediction and validation logic."""
import unittest
from predictor import predict_conditions

class PredictorTests(unittest.TestCase):
    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_conditions("")

    def test_unknown_input_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_conditions("xylophonic quasar flibbertigibbet")

    def test_known_input_returns_three_results(self):
        results = predict_conditions("fever, headache, body aches")
        self.assertEqual(len(results), 3)
        self.assertTrue(all("condition" in item for item in results))
        self.assertTrue(all(0 <= item["confidence"] <= 100 for item in results))

if __name__ == "__main__":
    unittest.main()
