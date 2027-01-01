"""TRAIN: gold feature table -> Spark MLlib PipelineModel -> MLflow (tracking + registry).

Steps
  1. read gold table, split train/test
  2. fit config-driven pipeline (impute / index / one-hot / assemble / estimator)
  3. log params, metrics, config to MLflow
  4. save native Spark model to s3a://<bucket>/models/<name>/<run_id>  (used for inference)
  5. log + register the model in MLflow Model Registry
  6. promote to alias `champion` if it beats the current champion on `primary_metric`

    spark-submit spark_jobs/ml/train.py
    spark-submit spark_jobs/ml/train.py --force-promote
"""
from __future__ import annotations

import argparse
import logging
import time

from pyspark.ml import PipelineModel
from pyspark.ml.feature import IndexToString, StringIndexer
from pyspark.sql import functions as F

from spark_jobs.common.config import lake_root, load_config
from spark_jobs.common.lakehouse import read_table
from spark_jobs.common.spark_session import get_spark
from spark_jobs.ml.model_utils import (
    LABEL,
    build_pipeline,
    evaluate,
    feature_columns,
    metric_higher_is_better,
    mlflow_client,
)

log = logging.getLogger("train")


def promote(client, name: str, alias: str, version: str, metric: str, value: float, force: bool) -> bool:
    from mlflow.exceptions import MlflowException

    current_value = None
    try:
        current = client.get_model_version_by_alias(name, alias)
        current_value = client.get_run(current.run_id).data.metrics.get(metric)
    except MlflowException:
        current = None

    better = metric_higher_is_better(metric)
    should = (force or current is None or current_value is None
              or (value > current_value if better else value < current_value))
    if should:
        client.set_registered_model_alias(name, alias, version)
        log.info("promoted %s v%s -> @%s (%s=%.4f, previous=%s)", name, version, alias, metric, value,
                 current_value)
    else:
        log.info("kept current @%s (%s=%.4f) - new model %s=%.4f", alias, metric, current_value, metric, value)
    return should


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-promote", action="store_true")
    args = ap.parse_args()

    import mlflow
    import mlflow.spark

    cfg = load_config()
    ml = cfg["ml"]
    spark = get_spark("ml_train")
    client = mlflow_client()
    mlflow.set_experiment(ml["experiment_name"])

    df = read_table(spark, "gold", cfg["lakehouse"]["gold_table"]).where(F.col(ml["label_col"]).isNotNull())
    numeric, categorical = feature_columns(df, ml)
    log.info("numeric=%s categorical=%s", numeric, categorical)

    # ---- label ----
    label_indexer = None
    if ml["task"] == "classification":
        label_indexer = StringIndexer(inputCol=ml["label_col"], outputCol=LABEL,
                                      stringOrderType="alphabetAsc").fit(
            df.withColumn(ml["label_col"], F.col(ml["label_col"]).cast("string")))
        df = label_indexer.transform(df.withColumn(ml["label_col"], F.col(ml["label_col"]).cast("string")))
    else:
        df = df.withColumn(LABEL, F.col(ml["label_col"]).cast("double"))

    train_df, test_df = df.randomSplit([1 - ml["test_size"], ml["test_size"]], seed=ml["seed"])
    train_df.cache()

    run_name = f"{ml['algorithm']}-{time.strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.log_params({
            "task": ml["task"], "algorithm": ml["algorithm"], "label_col": ml["label_col"],
            "numeric_cols": ",".join(numeric)[:500], "categorical_cols": ",".join(categorical)[:500],
            "n_features_raw": len(numeric) + len(categorical), "test_size": ml["test_size"],
            **{f"model__{k}": v for k, v in (ml.get("params") or {}).items()},
        })
        mlflow.log_dict(cfg, "pipeline_config.yaml")

        fitted = build_pipeline(ml, numeric, categorical).fit(train_df)
        stages = list(fitted.stages)
        if label_indexer is not None:
            stages.append(IndexToString(inputCol="prediction", outputCol="predicted_label",
                                        labels=label_indexer.labels))
        model = PipelineModel(stages=stages)

        metrics = evaluate(model.transform(test_df), ml)
        metrics.update({"train_rows": float(train_df.count()), "test_rows": float(test_df.count())})
        mlflow.log_metrics(metrics)
        log.info("metrics: %s", metrics)

        # native copy on the lakehouse -> fast, dependency-free loading for inference
        model_path = f"{lake_root()}/models/{ml['registered_model_name']}/{run_id}"
        model.write().overwrite().save(model_path)
        mlflow.set_tag("model_path", model_path)

        version = None
        try:
            mlflow.spark.log_model(model, artifact_path="model",
                                   registered_model_name=ml["registered_model_name"],
                                   dfs_tmpdir=f"{lake_root()}/_tmp/mlflow",
                                   pip_requirements=["pyspark==3.5.3"])
            versions = client.search_model_versions(f"run_id='{run_id}'")
            version = versions[0].version if versions else None
        except Exception as exc:  # registry is optional: inference falls back to best run
            log.warning("MLflow log/register model failed: %s", exc, exc_info=True)

        metric = ml["primary_metric"]
        if version is not None and metric in metrics:
            promote(client, ml["registered_model_name"], ml.get("model_alias", "champion"),
                    version, metric, metrics[metric], args.force_promote)

    log.info("done: run_id=%s version=%s", run_id, version)


if __name__ == "__main__":
    main()
