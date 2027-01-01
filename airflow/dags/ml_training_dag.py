"""ML training: gold features -> Spark MLlib -> MLflow registry (auto-promote @champion)."""
from airflow import DAG
from airflow.models.param import Param

from dag_utils import DEFAULT_ARGS, START_DATE, spark_task

with DAG(
    dag_id="ml_training",
    description="Train model on gold table, log to MLflow, promote if better",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={"force_promote": Param(False, type="boolean")},
    tags=["ml", "train", "mlflow"],
) as dag:
    spark_task(
        "train_and_register",
        "ml/train.py",
        args="{{ '--force-promote' if params.force_promote else '' }}",
    )
