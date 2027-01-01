"""Airflow DAGs parse without errors and have the expected shape."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("airflow.models")  # not just the repo's airflow/ folder

from airflow.models import DagBag

pytestmark = pytest.mark.airflow

DAGS_DIR = Path(__file__).resolve().parents[1] / "airflow" / "dags"
sys.path.insert(0, str(DAGS_DIR))


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAGS_DIR), include_examples=False)


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}


def test_expected_dags(dagbag):
    assert set(dagbag.dag_ids) == {"etl_lakehouse", "ml_training", "ml_inference", "full_pipeline"}


def upstream(dag, task_id):
    return {t.task_id for t in dag.get_task(task_id).upstream_list}


def test_etl_order(dagbag):
    dag = dagbag.get_dag("etl_lakehouse")
    assert upstream(dag, "silver_transform") == {"bronze_ingest"}
    assert upstream(dag, "gold_features") == {"silver_transform"}
    assert upstream(dag, "export_warehouse") == {"gold_features"}


def test_full_pipeline_order(dagbag):
    dag = dagbag.get_dag("full_pipeline")
    assert upstream(dag, "train_and_register") == {"gold_features"}
    assert upstream(dag, "batch_inference") == {"train_and_register"}


def test_tasks_spark_submit_existing_scripts(dagbag):
    root = DAGS_DIR.parents[1]
    for dag in dagbag.dags.values():
        for task in dag.tasks:
            cmd = task.bash_command
            assert cmd.startswith("docker exec spark-master spark-submit /opt/project/spark_jobs/")
            script = cmd.split("/opt/project/", 1)[1].split()[0]
            assert (root / script).is_file(), f"{dag.dag_id}.{task.task_id} -> missing {script}"


def test_training_param_renders_flag(dagbag):
    task = dagbag.get_dag("ml_training").get_task("train_and_register")
    assert "force_promote" in task.bash_command
