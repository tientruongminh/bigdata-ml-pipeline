"""Local end-to-end: bronze -> silver -> gold -> train (MLflow registry) -> batch inference.

Runs the real `main()` of every job. Kafka is replaced by writing the bronze table directly,
MinIO by a temp dir (LAKEHOUSE_ROOT), the MLflow server by a local file store and
PostgreSQL by an in-memory capture of `write_postgres`.
"""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("pyspark")
mlflow = pytest.importorskip("mlflow")

from pyspark.sql import functions as F

from spark_jobs.common import config as config_mod
from spark_jobs.common import lakehouse as lh
from spark_jobs.etl import bronze_ingest, export_warehouse, gold_features, silver_transform
from spark_jobs.ml import batch_inference, model_utils, train

pytestmark = [pytest.mark.spark, pytest.mark.integration]


@pytest.fixture
def pipeline_env(tmp_path, lake, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    config_mod.load_config.cache_clear()
    captured: dict[str, list] = {}

    def fake_write_postgres(df, table, mode="append"):
        captured.setdefault(table, []).append((mode, df.count(), df.columns))

    for module in (lh, export_warehouse, batch_inference):
        monkeypatch.setattr(module, "write_postgres", fake_write_postgres)
    yield captured
    config_mod.load_config.cache_clear()


def run(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


def write_bronze(json_df, records):
    kafka_rows = (json_df(records)
                  .withColumn("key", F.lit(None).cast("binary"))
                  .withColumn("value", F.col("value").cast("binary"))
                  .withColumn("topic", F.lit("raw_events"))
                  .withColumn("partition", F.lit(0))
                  .withColumn("offset", F.monotonically_increasing_id())
                  .withColumn("timestamp", F.current_timestamp()))
    lh.write_table(bronze_ingest.to_bronze(kafka_rows), "bronze", "events", mode="append",
                   partition_by=["ingest_date"])


def test_end_to_end(spark, json_df, records, pipeline_env, monkeypatch):
    captured = pipeline_env
    write_bronze(json_df, records + records[:30])          # 30 duplicates

    run(silver_transform, monkeypatch)
    run(gold_features, monkeypatch)
    run(export_warehouse, monkeypatch)
    assert lh.read_table(spark, "silver", "events_clean").count() == len(records)
    assert lh.read_table(spark, "gold", "features").count() == len(records)
    assert captured["analytics.features"][0][:2] == ("overwrite", len(records))

    # ---- train #1: registered + promoted to @champion
    run(train, monkeypatch)
    client = model_utils.mlflow_client()
    name = "bigdata_model"
    champion = client.get_model_version_by_alias(name, "champion")
    run1 = client.get_run(champion.run_id)
    assert run1.data.metrics["f1"] > 0.6
    assert run1.data.tags["model_path"].startswith(lh.table_path("models", name))

    # ---- train #2 with --force-promote: new version becomes champion
    run(train, monkeypatch, "--force-promote")
    champion2 = client.get_model_version_by_alias(name, "champion")
    assert int(champion2.version) == int(champion.version) + 1

    # ---- batch inference uses the champion
    run(batch_inference, monkeypatch)
    mode, n, cols = captured["ml.predictions_batch"][0]
    assert (mode, n) == ("append", len(records))
    assert {"record_id", "prediction", "predicted_label", "confidence", "actual_label"} <= set(cols)
    preds = lh.read_table(spark, "predictions", "batch")
    assert {r.model_version for r in preds.select("model_version").distinct().collect()} == {champion2.version}

    # ---- stream scoring path uses the schema saved by the silver job
    from spark_jobs.ml import stream_inference

    cfg = config_mod.load_config()
    model, meta = model_utils.load_model_for_inference(spark, cfg)
    events = silver_transform.parse_json(json_df(records[:7]), silver_transform.get_raw_schema(spark, cfg))
    assert stream_inference.score_events(events, model, cfg, meta, 0).count() == 7


def test_inference_falls_back_to_best_run_without_registry(spark, json_df, records, pipeline_env,
                                                           monkeypatch):
    write_bronze(json_df, records)
    run(silver_transform, monkeypatch)
    run(gold_features, monkeypatch)
    run(train, monkeypatch)

    cfg = dict(config_mod.load_config())
    cfg["ml"] = dict(cfg["ml"], registered_model_name="not_registered")
    _, meta = model_utils.load_model_for_inference(spark, cfg)
    assert meta["model_version"] == "unregistered"


class FakeVersion:
    def __init__(self, run_id):
        self.run_id = run_id


class FakeClient:
    def __init__(self, champion_metric=None):
        self.alias = None
        self.champion_metric = champion_metric

    def get_model_version_by_alias(self, name, alias):
        from mlflow.exceptions import MlflowException
        if self.champion_metric is None:
            raise MlflowException("no alias")
        return FakeVersion("old")

    def get_run(self, run_id):
        metrics = {"f1": self.champion_metric, "rmse": self.champion_metric}
        return SimpleNamespace(data=SimpleNamespace(metrics=metrics))

    def set_registered_model_alias(self, name, alias, version):
        self.alias = version


@pytest.mark.parametrize("current,new,metric,force,promoted", [
    (None, 0.5, "f1", False, True),     # no champion yet
    (0.8, 0.9, "f1", False, True),      # better (higher)
    (0.8, 0.7, "f1", False, False),     # worse
    (0.8, 0.7, "f1", True, True),       # forced
    (10.0, 8.0, "rmse", False, True),   # better (lower)
    (10.0, 12.0, "rmse", False, False),
])
def test_promotion_rule(current, new, metric, force, promoted):
    client = FakeClient(current)
    assert train.promote(client, "m", "champion", "2", metric, new, force) is promoted
    assert client.alias == ("2" if promoted else None)
