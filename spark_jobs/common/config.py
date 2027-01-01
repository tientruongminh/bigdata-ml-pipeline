"""Load configs/pipeline.yaml + infrastructure settings from environment (.env)."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import yaml


def env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


# Kept here (pure Python, no pyspark) so config can be validated anywhere, e.g. in CI.
ALGORITHMS = {
    "classification": {"logistic_regression", "random_forest", "gbt"},
    "regression": {"linear_regression", "random_forest", "gbt"},
}
METRICS = {
    "classification": {"f1", "accuracy", "weightedPrecision", "weightedRecall", "areaUnderROC", "areaUnderPR"},
    "regression": {"rmse", "mae", "r2"},
}
REQUIRED = {
    "lakehouse": ["bronze_table", "silver_table", "gold_table"],
    "ml": ["experiment_name", "registered_model_name", "task", "label_col", "algorithm",
           "test_size", "seed", "primary_metric"],
    "inference": ["batch_source_layer", "batch_source_table", "batch_output_table", "stream_output_table"],
}


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Raise ValueError listing every problem in pipeline.yaml (fail fast before Spark starts)."""
    errors = [f"missing `{section}.{key}`"
              for section, keys in REQUIRED.items() for key in keys
              if key not in (cfg.get(section) or {})]
    ml = cfg.get("ml") or {}
    task = ml.get("task")
    if task not in ALGORITHMS:
        errors.append(f"ml.task must be one of {sorted(ALGORITHMS)}, got {task!r}")
    else:
        if ml.get("algorithm") not in ALGORITHMS[task]:
            errors.append(f"ml.algorithm for {task} must be one of {sorted(ALGORITHMS[task])}, "
                          f"got {ml.get('algorithm')!r}")
        if ml.get("primary_metric") not in METRICS[task]:
            errors.append(f"ml.primary_metric for {task} must be one of {sorted(METRICS[task])}, "
                          f"got {ml.get('primary_metric')!r}")
    test_size = ml.get("test_size")
    if test_size is not None and not (isinstance(test_size, (int, float)) and 0 < test_size < 1):
        errors.append(f"ml.test_size must be in (0, 1), got {test_size!r}")
    if ml.get("label_col") and ml["label_col"] in (ml.get("categorical_cols") or []) + (ml.get("numeric_cols") or []):
        errors.append("ml.label_col must not also be listed as a feature column")
    for t in (cfg.get("warehouse") or {}).get("export_tables") or []:
        if not {"layer", "table", "target"} <= set(t):
            errors.append(f"warehouse.export_tables entry needs layer/table/target: {t}")
    if errors:
        raise ValueError("Invalid pipeline config:\n  - " + "\n  - ".join(errors))
    return cfg


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    path = path or env("PIPELINE_CONFIG", "/opt/project/configs/pipeline.yaml")
    with open(path, encoding="utf-8") as fh:
        return validate_config(yaml.safe_load(fh) or {})


def bucket() -> str:
    return env("LAKEHOUSE_BUCKET", "lakehouse")


def lake_root() -> str:
    """Root URI of the lakehouse. Defaults to the MinIO bucket; tests point it at a local dir."""
    return os.getenv("LAKEHOUSE_ROOT") or f"s3a://{bucket()}"


def jdbc_url() -> str:
    return (f"jdbc:postgresql://{env('POSTGRES_HOST', 'postgres')}:{env('POSTGRES_PORT', '5432')}"
            f"/{env('POSTGRES_DB', 'warehouse')}")


def jdbc_props() -> dict[str, str]:
    return {
        "user": env("POSTGRES_USER"),
        "password": env("POSTGRES_PASSWORD"),
        "driver": "org.postgresql.Driver",
    }
