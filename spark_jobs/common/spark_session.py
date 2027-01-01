"""SparkSession factory: Delta Lake + S3A (MinIO). Static settings live in spark-defaults.conf."""
from __future__ import annotations

import logging

from pyspark.sql import SparkSession

from spark_jobs.common.config import env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


def get_spark(app_name: str) -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.hadoop.fs.s3a.endpoint", env("MINIO_ENDPOINT", "http://minio:9000"))
        .config("spark.hadoop.fs.s3a.access.key", env("MINIO_ROOT_USER"))
        .config("spark.hadoop.fs.s3a.secret.key", env("MINIO_ROOT_PASSWORD"))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    logging.getLogger(app_name).info("SparkSession ready (master=%s)", spark.sparkContext.master)
    return spark
