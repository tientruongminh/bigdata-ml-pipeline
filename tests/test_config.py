"""configs/pipeline.yaml must always be valid - catches config typos in CI before any Spark run."""
import pytest

from spark_jobs.common.config import ALGORITHMS, METRICS, lake_root, validate_config


def test_repo_config_is_valid(cfg):
    validate_config(cfg)


def test_missing_keys_are_all_reported(cfg):
    del cfg["ml"]["label_col"]
    del cfg["lakehouse"]["gold_table"]
    with pytest.raises(ValueError) as exc:
        validate_config(cfg)
    assert "ml.label_col" in str(exc.value)
    assert "lakehouse.gold_table" in str(exc.value)


@pytest.mark.parametrize("task,algorithm,metric", [
    ("classification", "linear_regression", "f1"),
    ("regression", "logistic_regression", "rmse"),
    ("classification", "random_forest", "rmse"),
    ("regression", "gbt", "f1"),
    ("clustering", "kmeans", "f1"),
])
def test_invalid_task_algorithm_metric(cfg, task, algorithm, metric):
    cfg["ml"].update(task=task, algorithm=algorithm, primary_metric=metric)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize("task", sorted(ALGORITHMS))
def test_every_documented_combination_is_valid(cfg, task):
    for algorithm in ALGORITHMS[task]:
        for metric in METRICS[task]:
            cfg["ml"].update(task=task, algorithm=algorithm, primary_metric=metric)
            validate_config(cfg)


@pytest.mark.parametrize("size", [0, 1, 1.5, -0.1, "0.2"])
def test_test_size_range(cfg, size):
    cfg["ml"]["test_size"] = size
    with pytest.raises(ValueError, match="test_size"):
        validate_config(cfg)


def test_label_cannot_be_a_feature(cfg):
    cfg["ml"]["categorical_cols"].append(cfg["ml"]["label_col"])
    with pytest.raises(ValueError, match="label_col"):
        validate_config(cfg)


def test_lake_root_defaults_to_bucket(monkeypatch):
    monkeypatch.delenv("LAKEHOUSE_ROOT", raising=False)
    monkeypatch.setenv("LAKEHOUSE_BUCKET", "mybucket")
    assert lake_root() == "s3a://mybucket"
    monkeypatch.setenv("LAKEHOUSE_ROOT", "file:///tmp/lake")
    assert lake_root() == "file:///tmp/lake"
