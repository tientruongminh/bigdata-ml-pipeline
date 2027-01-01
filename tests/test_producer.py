"""Producer: file reading, JSON serialisation and the produce loop (Kafka is faked)."""
import json
import math
import sys

import pandas as pd
import pytest

from producer import producer as prod


@pytest.fixture
def csv_file(tmp_path):
    df = pd.DataFrame({
        "id": range(1, 26),
        "amount": [1.5] * 24 + [math.nan],
        "city": ["hn"] * 25,
        "ts": pd.date_range("2025-01-01", periods=25, freq="h"),
    })
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def test_to_records_converts_nan_to_null(csv_file):
    chunk = next(prod.read_chunks(csv_file, 100))
    records = prod.to_records(chunk, add_event_time=False)
    assert len(records) == 25
    assert records[-1]["amount"] is None
    json.dumps(records, allow_nan=False)  # must be strict JSON (no NaN)


def test_to_records_adds_event_time(csv_file):
    records = prod.to_records(next(prod.read_chunks(csv_file, 5)), add_event_time=True)
    assert all("event_time" in r for r in records)


@pytest.mark.parametrize("fmt", ["csv", "jsonl", "parquet"])
def test_read_chunks_formats(tmp_path, fmt):
    df = pd.DataFrame({"a": range(10), "b": list("abcdefghij")})
    path = tmp_path / f"f.{fmt}"
    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt == "jsonl":
        df.to_json(path, orient="records", lines=True)
    else:
        pytest.importorskip("pyarrow")
        df.to_parquet(path)
    chunks = list(prod.read_chunks(path, 4))
    assert [len(c) for c in chunks] == [4, 4, 2]


def test_read_chunks_rejects_unknown_format(tmp_path):
    path = tmp_path / "f.xlsx"
    path.write_text("x")
    with pytest.raises(ValueError):
        list(prod.read_chunks(path, 10))


def test_resolve_path_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(prod, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        prod.resolve_path("nope.csv")


class FakeProducer:
    def __init__(self, conf):
        self.conf = conf
        self.messages = []

    def produce(self, topic, value, key=None, on_delivery=None):
        self.messages.append((topic, key, json.loads(value)))

    def poll(self, _timeout=0):
        return 0

    def flush(self, _timeout=None):
        return 0


def run_main(monkeypatch, csv_file, *args) -> FakeProducer:
    fake = {}

    def factory(conf):
        fake["p"] = FakeProducer(conf)
        return fake["p"]

    monkeypatch.setattr(prod, "Producer", factory)
    monkeypatch.setattr(prod, "ensure_topic", lambda *a, **k: None)
    monkeypatch.setattr(prod.time, "sleep", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["producer", "--file", str(csv_file), "--topic", "t",
                                      "--batch-size", "10", "--interval", "0", *args])
    prod.main()
    return fake["p"]


def test_main_sends_every_row_with_key(monkeypatch, csv_file):
    p = run_main(monkeypatch, csv_file, "--key-column", "id")
    assert len(p.messages) == 25
    assert p.messages[0][0] == "t"
    assert p.messages[0][1] == b"1"
    assert p.messages[-1][2]["id"] == 25


def test_main_limit_and_skip(monkeypatch, csv_file):
    p = run_main(monkeypatch, csv_file, "--skip", "12", "--limit", "7")
    ids = [m[2]["id"] for m in p.messages]
    assert ids == list(range(13, 20))


def test_main_without_key(monkeypatch, csv_file):
    p = run_main(monkeypatch, csv_file, "--key-column", "")
    assert all(m[1] is None for m in p.messages)
