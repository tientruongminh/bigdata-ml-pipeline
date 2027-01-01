"""STREAMING INFERENCE: Kafka (raw events) -> same cleaning/features as ETL -> model -> sinks.

Mỗi micro-batch:
  raw JSON --parse--> silver.transform() --> gold.build_features() --> PipelineModel
  --> PostgreSQL (ml.predictions_stream) + Kafka topic KAFKA_PREDICTION_TOPIC + Delta predictions/stream

    spark-submit spark_jobs/ml/stream_inference.py                           # chạy liên tục
    spark-submit spark_jobs/ml/stream_inference.py --available-now           # xử lý phần tồn rồi dừng
    spark-submit spark_jobs/ml/stream_inference.py --starting-offsets earliest
"""
import argparse
import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from spark_jobs.common.config import env, load_config
from spark_jobs.common.kafka_io import read_kafka_stream
from spark_jobs.common.lakehouse import checkpoint_path, write_postgres, write_table
from spark_jobs.common.spark_session import get_spark
from spark_jobs.etl.gold_features import build_features
from spark_jobs.etl.silver_transform import get_raw_schema, parse_json, transform
from spark_jobs.ml.model_utils import load_model_for_inference, prediction_output

log = logging.getLogger("stream_inference")


def score_events(events: DataFrame, model, cfg: dict, meta: dict, batch_id: int) -> DataFrame:
    """One micro-batch of parsed events -> predictions (same cleaning/features as the ETL)."""
    scored = model.transform(build_features(transform(events)))
    return (prediction_output(scored, cfg, meta)
            .withColumn("inference_mode", F.lit("stream"))
            .withColumn("micro_batch_id", F.lit(batch_id).cast("long")))


def to_kafka_records(out: DataFrame) -> DataFrame:
    key = F.col("record_id") if "record_id" in out.columns else F.lit(None).cast("string")
    return out.select(key.alias("key"), F.to_json(F.struct(*out.columns)).alias("value"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--available-now", action="store_true")
    ap.add_argument("--starting-offsets", default="latest", choices=["latest", "earliest"])
    ap.add_argument("--model-version", default=None)
    args = ap.parse_args()

    cfg = load_config()
    inf = cfg["inference"]
    spark = get_spark("ml_stream_inference")

    model, meta = load_model_for_inference(spark, cfg, args.model_version)
    schema = get_raw_schema(spark, cfg)  # schema saved by the silver job (or configured file)

    raw = read_kafka_stream(spark, env("KAFKA_TOPIC", "raw_events"), starting_offsets=args.starting_offsets,
                            max_offsets_per_trigger=50_000)
    events = parse_json(
        raw.select(F.col("value").cast("string").alias("value"))
           .withColumn("ingest_time", F.current_timestamp()),
        schema,
    )

    out_topic = env("KAFKA_PREDICTION_TOPIC", "predictions")
    bootstrap = env("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")

    def score_batch(batch: DataFrame, batch_id: int) -> None:
        if batch.isEmpty():
            return
        out = score_events(batch, model, cfg, meta, batch_id).cache()
        write_postgres(out, inf["stream_output_table"], mode="append")
        write_table(out, "predictions", "stream", mode="append")
        (to_kafka_records(out)
            .write.format("kafka")
            .option("kafka.bootstrap.servers", bootstrap)
            .option("topic", out_topic)
            .save())
        log.info("micro-batch %d: %d predictions", batch_id, out.count())
        out.unpersist()

    writer = (events.writeStream.foreachBatch(score_batch)
              .option("checkpointLocation", checkpoint_path("inference/stream")))
    writer = (writer.trigger(availableNow=True) if args.available_now
              else writer.trigger(processingTime=f"{inf.get('stream_trigger_seconds', 10)} seconds"))

    query = writer.start()
    log.info("streaming inference started (model %s v%s) -> %s / topic %s",
             meta["model_name"], meta["model_version"], inf["stream_output_table"], out_topic)
    query.awaitTermination()


if __name__ == "__main__":
    main()
