"""ML inference:
  * batch_inference      : score the gold table with the @champion model -> PostgreSQL
  * stream_catch_up      : score every Kafka event not yet scored (availableNow) -> PostgreSQL + Kafka

For true real-time scoring run `make stream-inference` (long-running job, outside Airflow).
"""
from airflow import DAG

from dag_utils import DEFAULT_ARGS, START_DATE, spark_task

with DAG(
    dag_id="ml_inference",
    description="Batch + micro-batch (catch-up) inference with the champion model",
    default_args=DEFAULT_ARGS,
    start_date=START_DATE,
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["ml", "inference"],
) as dag:
    batch = spark_task("batch_inference", "ml/batch_inference.py")
    stream_catch_up = spark_task("stream_catch_up", "ml/stream_inference.py",
                                 args="--available-now --starting-offsets earliest")
    batch >> stream_catch_up
