import contextlib
import io
import math
import unittest

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_calibration.metrics import (
    _binary_log_loss,
    display_classification_calib_metrics,
)


class LogLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("spark-calibration-log-loss-tests")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def report(self, rows):
        df = self.spark.createDataFrame(rows, ["label", "score", "prediction"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            display_classification_calib_metrics(df)
        return dict(
            line.split(": ", 1)
            for line in output.getvalue().splitlines()
            if ": " in line and not line.startswith("delta:")
        )

    def test_log_loss_includes_correct_and_incorrect_boundary_predictions(self):
        rows = [
            (0, 1.0, 0.0),
            (1, 0.0, 1.0),
            (0, 0.0, 1.0),
            (1, 1.0, 0.0),
            (1, 0.8, 0.6),
            (0, 0.4, 0.7),
        ]
        result = self.report(rows)
        # Each column has two confidently wrong and two confidently correct
        # predictions. None of these four rows should disappear from the mean.
        epsilon = 1e-15
        boundary_loss = -2 * math.log(epsilon) - 2 * math.log1p(-epsilon)
        expected_score = (boundary_loss - math.log(0.8) - math.log(0.6)) / len(rows)
        expected_prediction = (boundary_loss - math.log(0.6) - math.log(0.3)) / len(
            rows
        )
        self.assertAlmostEqual(
            float(result["model log loss"]), expected_score, places=10
        )
        self.assertAlmostEqual(
            float(result["calibrated model log loss"]), expected_prediction, places=10
        )
        self.assertAlmostEqual(
            float(result["model brier score loss"]),
            sum((label - score) ** 2 for label, score, _ in rows) / len(rows),
        )

    def test_near_boundary_values_and_missing_probabilities(self):
        df = self.spark.createDataFrame(
            [(1, 1e-20), (0, 1.0 - 2.0**-52), (1, None), (0, 1.1)],
            ["label", "probability"],
        )
        results = df.select(
            _binary_log_loss(F.col("probability")).alias("loss")
        ).collect()
        self.assertAlmostEqual(results[0].loss, -math.log(1e-15), places=10)
        self.assertAlmostEqual(results[1].loss, -math.log(1e-15), places=10)
        self.assertIsNone(results[2].loss)
        self.assertIsNone(results[3].loss)

    def test_log_loss_for_interior_probabilities_is_unchanged(self):
        rows = [(0, 0.25, 0.1), (1, 0.75, 0.9)]
        result = self.report(rows)
        self.assertAlmostEqual(float(result["model log loss"]), -math.log(0.75))
        self.assertAlmostEqual(
            float(result["calibrated model log loss"]), -math.log(0.9)
        )


if __name__ == "__main__":
    unittest.main()
