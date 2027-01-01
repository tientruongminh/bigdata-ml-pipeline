"""Read/write helpers for the Delta lakehouse on MinIO and the PostgreSQL warehouse."""
from __future__ import annotations

import json
import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructType

from spark_jobs.common.config import jdbc_props, jdbc_url, lake_root

log = logging.getLogger("lakehouse")


def table_path(layer: str, table: str) -> str:
    return f"{lake_root()}/{layer}/{table}"


def checkpoint_path(name: str) -> str:
    return f"{lake_root()}/_checkpoints/{name}"


def schema_path(name: str) -> str:
    return f"{lake_root()}/_schemas/{name}"


def read_table(spark: SparkSession, layer: str, table: str) -> DataFrame:
    path = table_path(layer, table)
    log.info("read delta %s", path)
    return spark.read.format("delta").load(path)


def write_table(df: DataFrame, layer: str, table: str, mode: str = "overwrite",
                partition_by: list[str] | None = None) -> None:
    path = table_path(layer, table)
    writer = df.write.format("delta").mode(mode)
    writer = writer.option("overwriteSchema" if mode == "overwrite" else "mergeSchema", "true")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.save(path)
    log.info("wrote delta %s (mode=%s)", path, mode)


def write_postgres(df: DataFrame, table: str, mode: str = "append") -> None:
    df.write.jdbc(url=jdbc_url(), table=table, mode=mode, properties=jdbc_props())
    log.info("wrote postgres table %s (mode=%s)", table, mode)


# ---- raw JSON schema persistence (shared by silver batch job and streaming inference) ----
def save_schema(spark: SparkSession, name: str, schema: StructType) -> None:
    spark.createDataFrame([(schema.json(),)], ["schema"]).coalesce(1) \
        .write.mode("overwrite").text(schema_path(name))


def load_schema(spark: SparkSession, name: str) -> StructType:
    row = spark.read.text(schema_path(name)).first()
    if row is None:
        raise RuntimeError(f"No saved schema at {schema_path(name)} - run the silver job first")
    return StructType.fromJson(json.loads(row[0]))
