"""Kafka source helpers for Spark Structured Streaming."""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from spark_jobs.common.config import env


def read_kafka_stream(spark: SparkSession, topic: str | None = None,
                      starting_offsets: str = "earliest",
                      max_offsets_per_trigger: int | None = None) -> DataFrame:
    reader = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", env("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"))
        .option("subscribe", topic or env("KAFKA_TOPIC", "raw_events"))
        .option("startingOffsets", starting_offsets)
        .option("failOnDataLoss", "false")
    )
    if max_offsets_per_trigger:
        reader = reader.option("maxOffsetsPerTrigger", str(max_offsets_per_trigger))
    return reader.load()
