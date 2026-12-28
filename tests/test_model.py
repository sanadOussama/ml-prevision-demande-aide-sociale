import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from data import generate_communes, split_rows, to_xy
from model import LogisticRegression, sigmoid


class TestProject(unittest.TestCase):
    def test_sigmoid(self) -> None:
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertGreater(sigmoid(3), 0.9)

    def test_model_learns(self) -> None:
        rows = generate_communes(n=500)
        train_rows, test_rows = split_rows(rows)
        x_train, y_train = to_xy(train_rows)
        x_test, y_test = to_xy(test_rows)
        model = LogisticRegression(epochs=500).fit(x_train, y_train)
        predictions = model.predict(x_test)
        accuracy = sum(a == b for a, b in zip(y_test, predictions)) / len(y_test)
        self.assertGreater(accuracy, 0.70)


if __name__ == "__main__":
    unittest.main()
