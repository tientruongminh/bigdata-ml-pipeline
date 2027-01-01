"""GOLD: silver -> bảng feature sẵn sàng cho ML.

>>> PHẦN BẠN CẦN VIẾT: hàm `build_features(df)` (feature engineering theo dataset của bạn).

Quy tắc cho `build_features`:
  * STATELESS theo từng dòng (được tái sử dụng trong streaming inference để feature
    lúc train và lúc inference giống hệt nhau -> tránh training/serving skew).
  * Nếu cần feature dạng aggregate (vd: tổng chi tiêu 30 ngày / khách hàng), hãy tính ở
    bảng gold riêng trong `main()` rồi join - và nhớ rằng streaming inference sẽ không có
    các feature đó trừ khi bạn join thêm bảng lookup trong stream_inference.py.
"""
from __future__ import annotations

import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F  # noqa: F401  (dùng trong build_features)

from spark_jobs.common.config import load_config
from spark_jobs.common.lakehouse import read_table, write_table
from spark_jobs.common.spark_session import get_spark

log = logging.getLogger("gold")


# =====================================================================================
# TODO(dataset): feature engineering của bạn ở đây
# =====================================================================================
def build_features(df: DataFrame) -> DataFrame:
    """Ví dụ:
        return (df
            .withColumn("charges_per_month_tenure",
                        F.col("monthly_charges") / (F.col("tenure_months") + 1))
            .withColumn("is_long_term", (F.col("contract_type") != "month_to_month").cast("int")))
    """
    return df


def main() -> None:
    cfg = load_config()
    lake = cfg["lakehouse"]
    spark = get_spark("gold_features")

    silver = read_table(spark, "silver", lake["silver_table"])
    gold = build_features(silver)

    write_table(gold, "gold", lake["gold_table"], mode="overwrite")
    log.info("gold rows: %d", read_table(spark, "gold", lake["gold_table"]).count())


if __name__ == "__main__":
    main()
