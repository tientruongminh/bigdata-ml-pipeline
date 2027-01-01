"""Feature pipeline, estimators, metrics, output schema and streaming scoring (no MLflow needed)."""
import json

import pytest

pytest.importorskip("pyspark")

from pyspark.ml import PipelineModel
from pyspark.ml.feature import IndexToString, StringIndexer
from pyspark.sql import functions as F

from spark_jobs.common.config import ALGORITHMS
from spark_jobs.etl import silver_transform
from spark_jobs.ml import model_utils as mu

pytestmark = pytest.mark.spark
META = {"model_name": "m", "model_version": "1", "run_id": "r"}


def fit(df, ml):
    """Replicates the label handling + fitting done in train.py."""
    num, cat = mu.feature_columns(df, ml)
    df = df.where(F.col(ml["label_col"]).isNotNull())
    indexer = None
    if ml["task"] == "classification":
        df = df.withColumn(ml["label_col"], F.col(ml["label_col"]).cast("string"))
        indexer = StringIndexer(inputCol=ml["label_col"], outputCol=mu.LABEL, stringOrderType="alphabetAsc").fit(df)
        df = indexer.transform(df)
    else:
        df = df.withColumn(mu.LABEL, F.col(ml["label_col"]).cast("double"))
    stages = list(mu.build_pipeline(ml, num, cat).fit(df).stages)
    if indexer is not None:
        stages.append(IndexToString(inputCol="prediction", outputCol="predicted_label", labels=indexer.labels))
    return PipelineModel(stages=stages), df


@pytest.fixture
def silver(spark, json_df, records):
    raw = json_df(records)
    return silver_transform.parse_json(raw, silver_transform.infer_json_schema(spark, raw))


def test_algorithm_registry_matches_config():
    assert set(mu.CLASSIFIERS) == ALGORITHMS["classification"]
    assert set(mu.REGRESSORS) == ALGORITHMS["regression"]


def test_feature_columns_auto_detects_numeric(silver, cfg):
    num, cat = mu.feature_columns(silver, cfg["ml"])
    assert sorted(num) == ["age", "monthly_charges", "support_calls", "tenure_months"]  # no id / label
    assert cat == ["contract_type", "internet_service", "payment_method"]


def test_feature_columns_missing_column_raises(silver, cfg):
    cfg["ml"]["numeric_cols"] = ["does_not_exist"]
    with pytest.raises(ValueError, match="does_not_exist"):
        mu.feature_columns(silver, cfg["ml"])


@pytest.mark.parametrize("task,algorithm,label,params", [
    ("classification", "random_forest", "churn", {"numTrees": 10, "maxDepth": 4}),
    ("classification", "logistic_regression", "churn", {"maxIter": 20}),
    ("classification", "gbt", "churn", {"maxIter": 5}),
    ("classification", "logistic_regression", "internet_service", {"maxIter": 20}),   # multiclass string label
    ("regression", "linear_regression", "monthly_charges", {"maxIter": 20}),
    ("regression", "random_forest", "monthly_charges", {"numTrees": 10}),
    ("regression", "gbt", "monthly_charges", {"maxIter": 5}),
])
def test_train_evaluate_predict(silver, cfg, task, algorithm, label, params):
    ml = dict(cfg["ml"], task=task, algorithm=algorithm, label_col=label, params=params,
              categorical_cols=[c for c in cfg["ml"]["categorical_cols"] if c != label])
    cfg["ml"] = ml
    model, indexed = fit(silver, ml)

    metrics = mu.evaluate(model.transform(indexed), ml)
    if task == "classification":
        assert 0 <= metrics["f1"] <= 1
        assert ("areaUnderROC" in metrics) == (label == "churn")
    else:
        assert metrics["rmse"] >= 0

    # inference on rows WITHOUT the label column (streaming / real inference case)
    out = mu.prediction_output(model.transform(silver.drop(label)), cfg, META)
    rows = out.collect()
    assert len(rows) == silver.count()
    assert "actual_label" not in out.columns
    assert rows[0].record_id is not None and rows[0].model_version == "1"
    if task == "classification":
        labels = {r[label] for r in silver.select(F.col(label).cast("string").alias(label)).collect()}
        assert {r.predicted_label for r in rows} <= labels
        assert all(0 <= r.confidence <= 1 for r in rows)


def test_unseen_category_and_nulls_do_not_fail(spark, silver, cfg, json_df, records):
    model, _ = fit(silver, cfg["ml"])
    weird = dict(records[0], contract_type="brand_new_contract", age=None, monthly_charges=None)
    raw = json_df([weird])
    df = silver_transform.parse_json(raw, silver_transform.infer_json_schema(spark, json_df(records)))
    out = mu.prediction_output(model.transform(df), cfg, META).collect()
    assert len(out) == 1 and out[0].prediction is not None


def test_prediction_output_keeps_actual_label_and_passthrough(silver, cfg):
    cfg["inference"]["passthrough_cols"] = ["contract_type"]
    model, _ = fit(silver, cfg["ml"])
    out = mu.prediction_output(model.transform(silver), cfg, META)
    assert out.columns[:3] == ["record_id", "contract_type", "prediction"]
    assert {"predicted_label", "confidence", "actual_label", "model_name", "run_id", "predicted_at"} <= set(out.columns)


def test_stream_score_events_and_kafka_records(silver, cfg):
    from spark_jobs.ml import stream_inference as si

    model, _ = fit(silver, cfg["ml"])
    out = si.score_events(silver.limit(5), model, cfg, META, batch_id=3)
    assert {r.micro_batch_id for r in out.collect()} == {3}
    assert {r.inference_mode for r in out.collect()} == {"stream"}
    msgs = si.to_kafka_records(out).collect()
    assert len(msgs) == 5
    payload = json.loads(msgs[0].value)
    assert payload["record_id"] == msgs[0].key
    assert "predicted_label" in payload


@pytest.mark.parametrize("metric,higher", [("f1", True), ("areaUnderROC", True), ("r2", True),
                                          ("rmse", False), ("mae", False)])
def test_metric_direction(metric, higher):
    assert mu.metric_higher_is_better(metric) is higher
