"""Shared ML helpers: feature pipeline, estimators, metrics, MLflow model resolution, output schema.

The feature pipeline is config-driven (configs/pipeline.yaml -> ml) so it works for any
tabular dataset: numeric columns are cast + imputed, categorical columns are indexed +
one-hot encoded, everything is assembled into a `features` vector.
All preprocessing lives INSIDE the Spark PipelineModel, so batch and streaming inference
apply exactly the same transformations as training.
"""
from __future__ import annotations

import logging
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from spark_jobs.common.config import env

log = logging.getLogger("ml")

LABEL = "__label"
FEATURES = "features"

CLASSIFIERS = {
    "logistic_regression": "pyspark.ml.classification.LogisticRegression",
    "random_forest": "pyspark.ml.classification.RandomForestClassifier",
    "gbt": "pyspark.ml.classification.GBTClassifier",
}
REGRESSORS = {
    "linear_regression": "pyspark.ml.regression.LinearRegression",
    "random_forest": "pyspark.ml.regression.RandomForestRegressor",
    "gbt": "pyspark.ml.regression.GBTRegressor",
}
LOWER_IS_BETTER = {"rmse", "mae", "mse"}


# ----------------------------------------------------------------------------- features
def feature_columns(df: DataFrame, ml: dict) -> tuple[list[str], list[str]]:
    label, id_col = ml["label_col"], ml.get("id_col") or None
    excluded = {label, id_col, *(ml.get("exclude_cols") or [])}
    categorical = [c for c in (ml.get("categorical_cols") or []) if c in df.columns]
    numeric = ml.get("numeric_cols") or [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, NumericType) and f.name not in excluded and f.name not in categorical
    ]
    missing = [c for c in numeric + (ml.get("categorical_cols") or []) if c not in df.columns]
    if missing:
        raise ValueError(f"Configured feature columns not found in data: {missing}")
    if not numeric and not categorical:
        raise ValueError("No feature columns - set ml.numeric_cols / ml.categorical_cols in pipeline.yaml")
    return numeric, categorical


def _estimator(ml: dict):
    registry = CLASSIFIERS if ml["task"] == "classification" else REGRESSORS
    algo = ml["algorithm"]
    if algo not in registry:
        raise ValueError(f"algorithm '{algo}' not valid for task '{ml['task']}': {list(registry)}")
    module, cls = registry[algo].rsplit(".", 1)
    estimator_cls = getattr(__import__(module, fromlist=[cls]), cls)
    return estimator_cls(featuresCol=FEATURES, labelCol=LABEL, **(ml.get("params") or {}))


def build_pipeline(ml: dict, numeric: list[str], categorical: list[str]) -> Pipeline:
    casts = [f"CAST(`{c}` AS DOUBLE) AS `{c}__num`" for c in numeric]
    casts += [f"CAST(`{c}` AS STRING) AS `{c}__str`" for c in categorical]
    stages: list[Any] = [SQLTransformer(statement=f"SELECT *, {', '.join(casts)} FROM __THIS__")]

    inputs: list[str] = []
    if numeric:
        imputed = [f"{c}__imp" for c in numeric]
        stages.append(Imputer(inputCols=[f"{c}__num" for c in numeric], outputCols=imputed,
                              strategy="median"))
        inputs += imputed
    if categorical:
        idx = [f"{c}__idx" for c in categorical]
        ohe = [f"{c}__ohe" for c in categorical]
        stages.append(StringIndexer(inputCols=[f"{c}__str" for c in categorical], outputCols=idx,
                                    handleInvalid="keep"))
        stages.append(OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep"))
        inputs += ohe

    stages.append(VectorAssembler(inputCols=inputs, outputCol=FEATURES, handleInvalid="keep"))
    stages.append(_estimator(ml))
    return Pipeline(stages=stages)


# ----------------------------------------------------------------------------- metrics
def metric_higher_is_better(metric: str) -> bool:
    return metric not in LOWER_IS_BETTER


def evaluate(pred: DataFrame, ml: dict) -> dict[str, float]:
    if ml["task"] == "classification":
        metrics = {}
        for m in ("f1", "accuracy", "weightedPrecision", "weightedRecall"):
            ev = MulticlassClassificationEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=m)
            metrics[m] = ev.evaluate(pred)
        if pred.select(LABEL).distinct().count() == 2:
            for m in ("areaUnderROC", "areaUnderPR"):
                ev = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction",
                                                   metricName=m)
                metrics[m] = ev.evaluate(pred)
        return metrics
    return {m: RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=m).evaluate(pred)
            for m in ("rmse", "mae", "r2")}


# ----------------------------------------------------------------------------- MLflow
def mlflow_client():
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(env("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    return MlflowClient()


def load_model_for_inference(spark: SparkSession, cfg: dict,  # noqa: ARG001 (spark kept for API symmetry)
                             version: str | None = None) -> tuple[PipelineModel, dict[str, str]]:
    """Resolve the model to serve: explicit version > registry alias (champion) > best run."""
    from mlflow.exceptions import MlflowException

    ml = cfg["ml"]
    client = mlflow_client()
    name, alias = ml["registered_model_name"], ml.get("model_alias", "champion")

    run_id, resolved_version = None, None
    try:
        mv = (client.get_model_version(name, version) if version
              else client.get_model_version_by_alias(name, alias))
        run_id, resolved_version = mv.run_id, mv.version
    except MlflowException as exc:
        log.warning("registry lookup failed (%s) - falling back to best run", exc)
        exp = client.get_experiment_by_name(ml["experiment_name"])
        if exp is None:
            raise RuntimeError("No MLflow experiment found - run the training job first") from exc
        metric = ml["primary_metric"]
        order = "DESC" if metric_higher_is_better(metric) else "ASC"
        runs = client.search_runs([exp.experiment_id], filter_string="tags.model_path LIKE '%'",
                                  order_by=[f"metrics.{metric} {order}"], max_results=1)
        if not runs:
            raise RuntimeError("No trained model found - run the training job first") from exc
        run_id = runs[0].info.run_id

    model_path = client.get_run(run_id).data.tags["model_path"]
    log.info("loading model %s v%s (run %s) from %s", name, resolved_version, run_id, model_path)
    meta = {"model_name": name, "model_version": str(resolved_version or "unregistered"), "run_id": run_id}
    return PipelineModel.load(model_path), meta


# ----------------------------------------------------------------------------- output
def prediction_output(scored: DataFrame, cfg: dict, meta: dict[str, str]) -> DataFrame:
    """Uniform prediction schema for batch + streaming sinks."""
    ml, inf = cfg["ml"], cfg.get("inference") or {}
    cols = []
    id_col = ml.get("id_col")
    if id_col and id_col in scored.columns:
        cols.append(F.col(id_col).cast("string").alias("record_id"))
    cols += [F.col(c) for c in (inf.get("passthrough_cols") or []) if c in scored.columns]
    cols.append(F.col("prediction").cast("double").alias("prediction"))

    if ml["task"] == "classification":
        cols.append(F.col("predicted_label").alias("predicted_label") if "predicted_label" in scored.columns
                    else F.col("prediction").cast("string").alias("predicted_label"))
        cols.append(F.array_max(vector_to_array("probability")).alias("confidence")
                    if "probability" in scored.columns else F.lit(None).cast("double").alias("confidence"))
    if ml["label_col"] in scored.columns:
        cols.append(F.col(ml["label_col"]).cast("string").alias("actual_label"))

    cols += [F.lit(meta["model_name"]).alias("model_name"),
             F.lit(meta["model_version"]).alias("model_version"),
             F.lit(meta["run_id"]).alias("run_id"),
             F.current_timestamp().alias("predicted_at")]
    return scored.select(*cols)
