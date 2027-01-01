"""Helpers shared by all DAGs.

Tasks run Spark jobs with `docker exec spark-master spark-submit ...` so the Airflow image
stays small and all Spark/Java/Python ML dependencies live in the Spark image only.
"""
from datetime import datetime, timedelta

from airflow.operators.bash import BashOperator

SPARK_CONTAINER = "spark-master"
PROJECT_DIR = "/opt/project"

DEFAULT_ARGS = {
    "owner": "bigdata",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}
START_DATE = datetime(2025, 1, 1)


def spark_task(task_id: str, script: str, args: str = "", **kwargs) -> BashOperator:
    """BashOperator that spark-submits `spark_jobs/<script>` inside the Spark master container."""
    cmd = f"docker exec {SPARK_CONTAINER} spark-submit {PROJECT_DIR}/spark_jobs/{script} {args}".strip()
    return BashOperator(task_id=task_id, bash_command=cmd, **kwargs)
