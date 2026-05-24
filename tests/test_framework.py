from __future__ import annotations

import unittest

import numpy as np

from examples.linear_regression_demo import build_dataset as build_regression_dataset
from examples.linear_regression_demo import train_linear_regression
from examples.xor_demo import train_xor


class FrameworkTrainingTests(unittest.TestCase):
    def test_linear_regression_converges(self) -> None:
        _, loss, predictions = train_linear_regression(verbose=False)
        _, targets = build_regression_dataset()

        self.assertLess(loss, 1e-4)
        self.assertTrue(np.allclose(predictions, targets, atol=1e-2))

    def test_xor_converges(self) -> None:
        _, loss, predictions = train_xor(verbose=False)
        expected = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)

        self.assertLess(loss, 0.05)
        for prediction, label in zip(predictions.ravel(), expected):
            if label == 1.0:
                self.assertGreater(prediction, 0.9)
            else:
                self.assertLess(prediction, 0.1)


if __name__ == "__main__":
    unittest.main()
