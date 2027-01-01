"""Replay a dataset file into Kafka as a stream of JSON messages.

Dataset-agnostic: every row of the file becomes one JSON message.
Supported formats: .csv, .json / .jsonl (JSON lines), .parquet

Examples (inside the producer container):
    python -m producer.producer
    python -m producer.producer --file my_data.csv --batch-size 500 --interval 2
    python -m producer.producer --limit 5000 --loop
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Iterator

import pandas as pd
from confluent_kafka import KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("producer")

DATA_DIR = Path(os.getenv("DATA_DIR", "/data/raw"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream a dataset file into Kafka")
    p.add_argument("--file", default=os.getenv("DATASET_FILE", "sample_churn.csv"),
                   help="file name inside ./data/raw (or absolute path)")
    p.add_argument("--topic", default=os.getenv("KAFKA_TOPIC", "raw_events"))
    p.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"))
    p.add_argument("--key-column", default=os.getenv("PRODUCER_KEY_COLUMN", ""))
    p.add_argument("--batch-size", type=int, default=int(os.getenv("PRODUCER_BATCH_SIZE", "1000")))
    p.add_argument("--interval", type=float, default=float(os.getenv("PRODUCER_INTERVAL_SECONDS", "1")))
    p.add_argument("--partitions", type=int, default=int(os.getenv("KAFKA_PARTITIONS", "3")))
    p.add_argument("--limit", type=int, default=0, help="max records to send (0 = all)")
    p.add_argument("--skip", type=int, default=0, help="skip the first N records")
    p.add_argument("--loop", action="store_true", help="replay the file forever")
    p.add_argument("--add-event-time", action="store_true",
                   help="add an `event_time` field (UTC ISO) to every message")
    return p.parse_args()


def resolve_path(name: str) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Put your file in ./data/raw/")
    return path


def read_chunks(path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from pd.read_csv(path, chunksize=chunksize)
    elif suffix in (".json", ".jsonl", ".ndjson"):
        yield from pd.read_json(path, lines=True, chunksize=chunksize)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        for start in range(0, len(df), chunksize):
            yield df.iloc[start:start + chunksize]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def ensure_topic(bootstrap: str, topic: str, partitions: int) -> None:
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        return
    futures = admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
    try:
        futures[topic].result()
        log.info("Created topic %s (%d partitions)", topic, partitions)
    except KafkaException as exc:  # topic created concurrently
        log.warning("create_topics: %s", exc)


def to_records(chunk: pd.DataFrame, add_event_time: bool) -> list[dict]:
    # to_json handles NaN -> null and timestamps -> ISO strings
    records = json.loads(chunk.to_json(orient="records", date_format="iso"))
    if add_event_time:
        now = pd.Timestamp.utcnow().isoformat()
        for r in records:
            r["event_time"] = now
    return records


def _on_delivery(err, _msg):
    if err is not None:
        log.error("Delivery failed: %s", err)


def main() -> None:
    args = parse_args()
    path = resolve_path(args.file)
    ensure_topic(args.bootstrap, args.topic, args.partitions)

    producer = Producer({
        "bootstrap.servers": args.bootstrap,
        "linger.ms": 50,
        "compression.type": "lz4",
        "queue.buffering.max.messages": 200000,
    })
    log.info("Streaming %s -> topic '%s' | batch=%d interval=%.1fs",
             path.name, args.topic, args.batch_size, args.interval)

    sent, skipped = 0, 0
    try:
        while True:
            for chunk in read_chunks(path, args.batch_size):
                records = to_records(chunk, args.add_event_time)
                if skipped < args.skip:
                    drop = min(args.skip - skipped, len(records))
                    records, skipped = records[drop:], skipped + drop
                if args.limit:
                    records = records[: max(args.limit - sent, 0)]
                if not records:
                    if args.limit and sent >= args.limit:
                        break
                    continue

                for rec in records:
                    key = rec.get(args.key_column) if args.key_column else None
                    payload = json.dumps(rec, ensure_ascii=False).encode("utf-8")
                    while True:
                        try:
                            producer.produce(args.topic, value=payload,
                                             key=None if key is None else str(key).encode("utf-8"),
                                             on_delivery=_on_delivery)
                            break
                        except BufferError:
                            producer.poll(0.5)
                    producer.poll(0)
                producer.flush()
                sent += len(records)
                log.info("sent %d records (total %d)", len(records), sent)
                if args.limit and sent >= args.limit:
                    break
                time.sleep(args.interval)

            if not args.loop or (args.limit and sent >= args.limit):
                break
            log.info("Reached end of file, replaying (--loop)")
    except KeyboardInterrupt:
        log.info("Stopped by user")
    finally:
        producer.flush(10)
        log.info("Done. Total sent: %d", sent)


if __name__ == "__main__":
    main()
