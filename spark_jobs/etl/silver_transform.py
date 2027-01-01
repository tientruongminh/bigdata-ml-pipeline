"""SILVER: bronze (raw JSON) -> parsed + cleaned Delta table.

>>> PHẦN BẠN CẦN VIẾT: hàm `transform(df)` bên dưới (làm sạch / chuẩn hoá theo dataset của bạn).

Quy tắc cho `transform`:
  * Chỉ dùng các phép biến đổi STATELESS theo từng dòng (cast, filter, withColumn, when, ...)
    vì hàm này được tái sử dụng trong streaming inference (spark_jobs/ml/stream_inference.py).
  * Không dùng groupBy / join với bảng khác / dropDuplicates ở đây - khử trùng lặp đã có trong main().
"""
from __future__ import annotations

import json
import logging

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

from spark_jobs.common.config import load_config
from spark_jobs.common.lakehouse import load_schema, read_table, save_schema, write_table
from spark_jobs.common.spark_session import get_spark

log = logging.getLogger("silver")


# =====================================================================================
# TODO(dataset): viết logic làm sạch của bạn ở đây
# =====================================================================================
def transform(df: DataFrame) -> DataFrame:
    """Row-level cleaning. Input = các cột đã parse từ JSON (+ ingest_time).

    Ví dụ:
        return (df
            .withColumn("age", F.col("age").cast("int"))
            .filter(F.col("age").between(0, 120))
            .withColumn("contract_type", F.lower(F.trim("contract_type"))))
    """
    return df


# =====================================================================================
# Generic plumbing - thường không cần sửa
# =====================================================================================
def get_raw_schema(spark: SparkSession, cfg: dict, bronze: DataFrame | None = None) -> StructType:
    """Schema của message JSON: từ file cấu hình > schema đã lưu > tự suy luận từ bronze."""
    lake = cfg["lakehouse"]
    name = lake["bronze_table"]
    schema_file = lake.get("raw_schema_file") or ""
    if schema_file:
        with open(schema_file, encoding="utf-8") as fh:
            return StructType.fromJson(json.load(fh))
    if bronze is None:
        return load_schema(spark, name)

    schema = infer_json_schema(spark, bronze.select("value").where(F.col("value").isNotNull()))
    save_schema(spark, name, schema)
    log.info("inferred raw schema: %s", schema.simpleString())
    return schema


def infer_json_schema(spark: SparkSession, json_col_df: DataFrame) -> StructType:
    """Infer the schema of a single string column of JSON documents, entirely in the JVM
    (equivalent to Scala `spark.read.json(Dataset[String])`; no Python workers involved)."""
    jvm = spark.sparkContext._jvm
    jds = getattr(json_col_df._jdf, "as")(jvm.org.apache.spark.sql.Encoders.STRING())
    schema = StructType.fromJson(json.loads(spark._jsparkSession.read().json(jds).schema().json()))
    return StructType([f for f in schema.fields if f.name != "_corrupt_record"])


def parse_json(df: DataFrame, schema: StructType, keep: tuple[str, ...] = ("ingest_time",)) -> DataFrame:
    extra = [c for c in keep if c in df.columns]
    return (df.select(F.from_json(F.col("value"), schema).alias("d"), *extra)
              .where(F.col("d").isNotNull())
              .select("d.*", *extra))


def deduplicate(df: DataFrame, keys: list[str]) -> DataFrame:
    if not keys:
        return df.dropDuplicates()
    order = F.col("ingest_time").desc() if "ingest_time" in df.columns else F.lit(1)
    w = Window.partitionBy(*keys).orderBy(order)
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")


def main() -> None:
    cfg = load_config()
    lake = cfg["lakehouse"]
    spark = get_spark("silver_transform")

    bronze = read_table(spark, "bronze", lake["bronze_table"])
    schema = get_raw_schema(spark, cfg, bronze)
    silver = deduplicate(transform(parse_json(bronze, schema)), lake.get("dedup_keys") or [])

    write_table(silver, "silver", lake["silver_table"], mode="overwrite")
    log.info("silver rows: %d", read_table(spark, "silver", lake["silver_table"]).count())


if __name__ == "__main__":
    main()
