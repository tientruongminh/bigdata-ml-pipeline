"""Bronze / Silver / Gold building blocks on a local SparkSession."""
import json

import pytest

pytest.importorskip("pyspark")

from pyspark.sql import functions as F

from spark_jobs.common import lakehouse as lh
from spark_jobs.etl import bronze_ingest, gold_features, silver_transform

pytestmark = pytest.mark.spark


def kafka_like(json_df, records):
    """Static DataFrame shaped like the Kafka source (key, value, topic, partition, offset, timestamp)."""
    return (json_df(records)
            .withColumn("key", F.lit("k").cast("binary"))
            .withColumn("value", F.col("value").cast("binary"))
            .withColumn("topic", F.lit("raw_events"))
            .withColumn("partition", F.lit(0))
            .withColumn("offset", F.monotonically_increasing_id())
            .withColumn("timestamp", F.current_timestamp()))


def test_to_bronze_schema(json_df, records):
    bronze = bronze_ingest.to_bronze(kafka_like(json_df, records[:5]))
    assert bronze.columns == ["kafka_key", "value", "topic", "kafka_partition", "kafka_offset",
                              "kafka_timestamp", "ingest_time", "ingest_date"]
    assert dict(bronze.dtypes)["value"] == "string"
    assert bronze.count() == 5


def test_infer_schema_parse_and_types(spark, json_df, records):
    raw = json_df(records)
    schema = silver_transform.infer_json_schema(spark, raw)
    types = {f.name: f.dataType.simpleString() for f in schema.fields}
    assert types["id"] == "bigint"
    assert types["monthly_charges"] == "double"
    assert types["contract_type"] == "string"
    parsed = silver_transform.parse_json(raw, schema)
    assert parsed.count() == len(records)
    assert parsed.where(F.col("monthly_charges").isNull()).count() == len(records) // 50


def test_infer_schema_ignores_corrupt_records(spark, json_df):
    raw = json_df([{"a": 1}]).union(spark.createDataFrame([("not json",)], "value string"))
    schema = silver_transform.infer_json_schema(spark, raw)
    assert [f.name for f in schema.fields] == ["a"]


def test_deduplicate_keeps_latest(spark):
    df = spark.createDataFrame(
        [(1, "old", "2025-01-01 00:00:00"), (1, "new", "2025-01-02 00:00:00"), (2, "x", "2025-01-01 00:00:00")],
        "id int, v string, ingest_time string",
    ).withColumn("ingest_time", F.to_timestamp("ingest_time"))
    out = {r.id: r.v for r in silver_transform.deduplicate(df, ["id"]).collect()}
    assert out == {1: "new", 2: "x"}
    assert silver_transform.deduplicate(df.drop("ingest_time").union(df.drop("ingest_time")), []).count() == 3


def test_schema_roundtrip(spark, lake, cfg, json_df, records):
    raw = json_df(records[:20])
    inferred = silver_transform.get_raw_schema(spark, cfg, raw)        # infers + saves
    loaded = silver_transform.get_raw_schema(spark, cfg)               # loads saved
    assert loaded == inferred


def test_transform_and_build_features_work_on_streams(spark, tmp_path, json_df, records):
    """Streaming checkpoints need the local Hadoop FS.
    """
    from conftest import NO_LOCAL_FS, NO_LOCAL_FS_REASON
    if NO_LOCAL_FS:
        pytest.skip(NO_LOCAL_FS_REASON)
    """transform()/build_features() must stay stateless: they are reused by streaming inference."""
    src = tmp_path / "stream_src"
    src.mkdir()
    (src / "part.json").write_text("\n".join(json.dumps(r) for r in records[:10]))
    schema = silver_transform.infer_json_schema(spark, json_df(records[:10]))
    stream = spark.readStream.schema(schema).json(str(src))
    out = gold_features.build_features(silver_transform.transform(stream))
    assert out.isStreaming
    q = (out.writeStream.format("memory").queryName("stateless_check")
         .trigger(availableNow=True).start())
    q.awaitTermination()
    assert spark.table("stateless_check").count() == 10


def test_delta_write_read(spark, lake):
    df = spark.range(5).withColumn("x", F.col("id") * 2)
    lh.write_table(df, "gold", "t")
    lh.write_table(df.withColumn("y", F.lit(1)), "gold", "t", mode="append")   # mergeSchema
    back = lh.read_table(spark, "gold", "t")
    assert back.count() == 10
    assert "y" in back.columns
    assert lh.table_path("gold", "t") == f"{lake}/gold/t"
