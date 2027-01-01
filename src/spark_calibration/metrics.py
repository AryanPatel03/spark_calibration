from pyspark.ml.evaluation import BinaryClassificationEvaluator
import pyspark.sql.functions as F

from pyspark.sql.dataframe import DataFrame


_LOG_LOSS_EPSILON = 1e-15


def _clip_probability(probability):
    # Keep nulls and out-of-range scores unchanged rather than making them valid.
    return F.when(
        probability.between(0.0, 1.0),
        F.greatest(
            F.lit(_LOG_LOSS_EPSILON),
            F.least(probability, F.lit(1.0 - _LOG_LOSS_EPSILON)),
        ),
    ).otherwise(probability)


def _binary_log_loss(probability):
    label = F.col("label")
    # Clip each part independently so 1 - (1 - epsilon) cannot lose precision.
    return -label * F.log(_clip_probability(probability)) - (1 - label) * F.log(
        _clip_probability(1 - probability)
    )


def display_classification_calib_metrics(df: DataFrame):
    """Print pre and post calibration metrics for comparison.

    Log loss clips valid probabilities to a tolerance of 1e-15 so that
    predictions at zero or one are included in the average.

    Args:
        df: dataframe with score, label and prediction(calibratied score) columns
    """

    assert (
        "score" in df.columns and "label" in df.columns and "prediction" in df.columns
    ), "score and label columns should be present in the dataframe"

    model_bs = df.select(F.avg(F.pow(df["label"] - df["score"], 2))).collect()[0][0]
    model_ll = df.select(F.avg(_binary_log_loss(F.col("score")))).collect()[0][0]

    model_aucpr = BinaryClassificationEvaluator(
        rawPredictionCol="score", metricName="areaUnderPR"
    ).evaluate(df)
    model_roc_auc = BinaryClassificationEvaluator(
        rawPredictionCol="score", metricName="areaUnderROC"
    ).evaluate(df)
    iso_bs = df.select(F.avg(F.pow(df["label"] - df["prediction"], 2))).collect()[0][0]

    print(f"model brier score loss: {model_bs}")
    print(f"calibrated model brier score loss: {iso_bs}")

    print(f"delta: {round((iso_bs/model_bs - 1) * 100, 2)}%")
    iso_ll = df.select(F.avg(_binary_log_loss(F.col("prediction")))).collect()[0][0]

    print("")

    print(f"model log loss: {model_ll}")
    print(f"calibrated model log loss: {iso_ll}")
    print(f"delta: {round((iso_ll/model_ll - 1) * 100, 2)}%")
    iso_aucpr = BinaryClassificationEvaluator(
        rawPredictionCol="prediction", metricName="areaUnderPR"
    ).evaluate(df)

    print("")

    print(f"model aucpr: {model_aucpr}")
    print(f"calibrated model aucpr: {iso_aucpr}")
    print(f"delta: {round((iso_aucpr/model_aucpr - 1) * 100, 2)}%")
    iso_roc_auc = BinaryClassificationEvaluator(
        rawPredictionCol="prediction", metricName="areaUnderROC"
    ).evaluate(df)

    print("")

    print(f"model roc_auc: {model_roc_auc}")
    print(f"calibrated model roc_auc: {iso_roc_auc}")
    print(f"delta: {round((iso_roc_auc/model_roc_auc - 1) * 100, 2)}%")
