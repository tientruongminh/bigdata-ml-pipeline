"""End-to-end: ETL -> train -> batch inference, in a single DAG run."""
from airflow import DAG

from dag_utils import DEFAULT_ARGS, START_DATE, spark_task

with DAG(
    dag_id="full_pipeline",
    description="Kafka -> Bronze -> Silver -> Gold -> Train (MLflow) -> Batch inference",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["etl", "ml", "end-to-end"],
) as dag:
    bronze = spark_task("bronze_ingest", "etl/bronze_ingest.py")
    silver = spark_task("silver_transform", "etl/silver_transform.py")
    gold = spark_task("gold_features", "etl/gold_features.py")
    export = spark_task("export_warehouse", "etl/export_warehouse.py")
    train = spark_task("train_and_register", "ml/train.py")
    infer = spark_task("batch_inference", "ml/batch_inference.py")

    bronze >> silver >> gold >> [export, train]
    train >> infer
