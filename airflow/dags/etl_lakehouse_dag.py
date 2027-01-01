"""ETL: Kafka -> Bronze -> Silver -> Gold -> (PostgreSQL warehouse)."""
from airflow import DAG

from dag_utils import DEFAULT_ARGS, START_DATE, spark_task

with DAG(
    dag_id="etl_lakehouse",
    description="Kafka -> Bronze -> Silver -> Gold (Delta Lake on MinIO) -> PostgreSQL",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,          # chạy tay; đổi thành "@hourly" / cron nếu muốn
    catchup=False,
    max_active_runs=1,
    tags=["etl", "spark", "delta"],
) as dag:
    bronze = spark_task("bronze_ingest", "etl/bronze_ingest.py")
    silver = spark_task("silver_transform", "etl/silver_transform.py")
    gold = spark_task("gold_features", "etl/gold_features.py")
    export = spark_task("export_warehouse", "etl/export_warehouse.py")

    bronze >> silver >> gold >> export
