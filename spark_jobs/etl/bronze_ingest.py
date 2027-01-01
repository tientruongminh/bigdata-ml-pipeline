"""BRONZE: Kafka topic -> Delta table (raw JSON, schema-agnostic).

Không cần sửa file này khi đổi dataset: mỗi message được lưu nguyên dạng chuỗi JSON
cùng metadata Kafka. Việc parse/làm sạch nằm ở silver_transform.py.

    spark-submit spark_jobs/etl/bronze_ingest.py                # availableNow: đọc hết rồi dừng (dùng cho Airflow)
    spark-submit spark_jobs/etl/bronze_ingest.py --continuous   # chạy liên tục, micro-batch mỗi 10s
"""
import argparse
import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from spark_jobs.common.config import env, load_config
from spark_jobs.common.kafka_io import read_kafka_stream
from spark_jobs.common.lakehouse import checkpoint_path, table_path
from spark_jobs.common.spark_session import get_spark

log = logging.getLogger("bronze")


def to_bronze(raw: DataFrame) -> DataFrame:
    """Kafka source rows (key, value, topic, partition, offset, timestamp) -> bronze schema."""
    return (
        raw.select(
            F.col("key").cast("string").alias("kafka_key"),
            F.col("value").cast("string").alias("value"),
            F.col("topic"),
            F.col("partition").alias("kafka_partition"),
            F.col("offset").alias("kafka_offset"),
            F.col("timestamp").alias("kafka_timestamp"),
        )
        .withColumn("ingest_time", F.current_timestamp())
        .withColumn("ingest_date", F.to_date("ingest_time"))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--trigger-seconds", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config()
    table = cfg["lakehouse"]["bronze_table"]
    spark = get_spark("bronze_ingest")

    raw = read_kafka_stream(spark, env("KAFKA_TOPIC", "raw_events"), max_offsets_per_trigger=200_000)
    bronze = to_bronze(raw)

    writer = (
        bronze.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", checkpoint_path(f"bronze/{table}"))
        .partitionBy("ingest_date")
    )
    writer = (writer.trigger(processingTime=f"{args.trigger_seconds} seconds") if args.continuous
              else writer.trigger(availableNow=True))

    query = writer.start(table_path("bronze", table))
    log.info("bronze stream started -> %s", table_path("bronze", table))
    query.awaitTermination()
    log.info("bronze ingest finished")


if __name__ == "__main__":
    main()
