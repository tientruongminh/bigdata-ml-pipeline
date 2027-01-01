"""Export lakehouse tables (configured in pipeline.yaml -> warehouse.export_tables) to PostgreSQL.

Bảng đích được Spark JDBC tự tạo (mode overwrite) - không cần viết DDL.
"""
import logging

from spark_jobs.common.config import load_config
from spark_jobs.common.lakehouse import read_table, write_postgres
from spark_jobs.common.spark_session import get_spark

log = logging.getLogger("warehouse")


def main() -> None:
    cfg = load_config()
    tables = (cfg.get("warehouse") or {}).get("export_tables") or []
    if not tables:
        log.info("no warehouse.export_tables configured - nothing to do")
        return

    spark = get_spark("export_warehouse")
    for t in tables:
        df = read_table(spark, t["layer"], t["table"])
        write_postgres(df, t["target"], mode="overwrite")


if __name__ == "__main__":
    main()
