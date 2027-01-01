"""Shared fixtures.

Test levels (pytest markers, see pyproject.toml):
  * (none)       pure Python - producer, config.                    needs: pandas, pyyaml, confluent-kafka
  * spark        local SparkSession + Delta on a temp dir.          needs: Java 17, pyspark, delta-spark
  * integration  whole pipeline locally (bronze->...->inference)    needs: + mlflow-skinny
  * airflow      DAG parsing.                                       needs: apache-airflow

No Docker, Kafka, MinIO, Postgres or MLflow server is required: the lakehouse root is pointed
at a temp dir (LAKEHOUSE_ROOT) and MLflow uses a local file store.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Env the Spark jobs expect; harmless defaults for local runs.
for key, value in {
    "MINIO_ENDPOINT": "http://localhost:9000",
    "MINIO_ROOT_USER": "test",
    "MINIO_ROOT_PASSWORD": "test",
    "POSTGRES_USER": "test",
    "POSTGRES_PASSWORD": "test",
    "PIPELINE_CONFIG": str(ROOT / "configs" / "pipeline.yaml"),
}.items():
    os.environ.setdefault(key, value)

# Native Windows without Hadoop's winutils.exe cannot use the local Hadoop filesystem
# (Delta writes, checkpoints, --packages). Such tests are skipped there; CI (Linux) runs all.
_hadoop_home = os.environ.get("HADOOP_HOME", "")
NO_LOCAL_FS = os.name == "nt" and not (Path(_hadoop_home) / "bin" / "winutils.exe").is_file()
NO_LOCAL_FS_REASON = "needs Hadoop local FS (winutils.exe on Windows) - runs in Linux CI"


@pytest.fixture
def cfg() -> dict:
    with open(ROOT / "configs" / "pipeline.yaml", encoding="utf-8") as fh:
        return copy.deepcopy(yaml.safe_load(fh))


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    warehouse = tmp_path_factory.mktemp("spark-warehouse")
    builder = (
        SparkSession.builder.master("local[2]").appName("pytest")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.warehouse.dir", str(warehouse))
    )
    if NO_LOCAL_FS:
        session = builder.getOrCreate()
    else:
        delta = pytest.importorskip("delta")
        builder = (builder
                   .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
                   .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
        session = delta.configure_spark_with_delta_pip(builder).getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def lake(tmp_path, monkeypatch) -> str:
    """Point the lakehouse at a temp dir instead of s3a://lakehouse."""
    if NO_LOCAL_FS:
        pytest.skip(NO_LOCAL_FS_REASON)
    root = (tmp_path / "lake").as_uri()
    monkeypatch.setenv("LAKEHOUSE_ROOT", root)
    return root


@pytest.fixture
def json_df(spark, tmp_path):
    """Build a DataFrame with a single `value` column of JSON strings (like bronze).

    Goes through a text file so no Python worker is needed (keeps tests JVM-only and fast).
    """
    counter = {"n": 0}

    def make(records: list[dict]):
        counter["n"] += 1
        path = tmp_path / f"records_{counter['n']}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        return spark.read.text(str(path))

    return make


def churn_records(n: int = 400, seed: int = 7) -> list[dict]:
    """Small deterministic churn-like dataset matching configs/pipeline.yaml defaults."""
    import random

    rnd = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        contract = rnd.choice(["month_to_month", "one_year", "two_year"])
        tenure = rnd.randint(0, 72)
        calls = rnd.randint(0, 6)
        score = (contract == "month_to_month") * 1.5 + calls * 0.4 - tenure * 0.03 + rnd.gauss(0, 0.5)
        rows.append({
            "id": i,
            "age": rnd.randint(18, 80),
            "tenure_months": tenure,
            "monthly_charges": None if i % 50 == 0 else round(rnd.uniform(20, 120), 2),
            "support_calls": calls,
            "contract_type": contract,
            "internet_service": rnd.choice(["dsl", "fiber", "none"]),
            "payment_method": rnd.choice(["card", "bank_transfer", "cash"]),
            "churn": int(score > 0.5),
        })
    return rows


@pytest.fixture
def records() -> list[dict]:
    return churn_records()
