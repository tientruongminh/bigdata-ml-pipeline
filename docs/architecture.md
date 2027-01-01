# Kiến trúc chi tiết

## 1. Luồng dữ liệu

```mermaid
flowchart LR
    subgraph SRC[Nguồn]
        F[(data/raw/*.csv / jsonl / parquet)]
    end
    subgraph STREAM[Streaming]
        P[Producer<br/>confluent-kafka] --> K[(Kafka topic<br/>raw_events)]
    end
    subgraph LAKE[Lakehouse - Delta Lake on MinIO]
        B[Bronze<br/>raw JSON + metadata]
        S[Silver<br/>parsed + cleaned + dedup]
        G[Gold<br/>feature table]
    end
    subgraph ML[ML - Spark MLlib + MLflow]
        T[Train<br/>train.py]
        R[(MLflow<br/>tracking + registry<br/>@champion)]
        BI[Batch inference]
        SI[Streaming inference]
    end
    subgraph OUT[Outputs]
        PG[(PostgreSQL<br/>ml.predictions_*<br/>analytics.*)]
        KP[(Kafka topic<br/>predictions)]
        DP[(Delta<br/>predictions/*)]
    end

    F --> P
    K -- Spark Structured Streaming --> B --> S --> G
    G --> T --> R
    R --> BI
    R --> SI
    G --> BI
    K -- real-time --> SI
    BI --> PG & DP
    SI --> PG & KP & DP
    G -- export_warehouse --> PG
    AF{{Airflow}} -.điều phối.-> B & S & G & T & BI
```

## 2. Layout trên MinIO (`s3a://lakehouse/...`)

| Đường dẫn | Nội dung |
|---|---|
| `bronze/events/` | Delta, partition theo `ingest_date`. Cột: `kafka_key, value (JSON string), topic, kafka_partition, kafka_offset, kafka_timestamp, ingest_time` |
| `silver/events_clean/` | Delta, các cột của JSON + `ingest_time`, đã qua `transform()` và dedup |
| `gold/features/` | Delta, output của `build_features()` |
| `predictions/batch/`, `predictions/stream/` | Delta, lịch sử prediction |
| `models/<model_name>/<run_id>/` | Spark `PipelineModel` gốc (inference load từ đây) |
| `_schemas/events/` | Schema JSON của message Kafka (suy luận ở job silver, dùng lại khi stream inference) |
| `_checkpoints/...` | Checkpoint Structured Streaming (bronze, stream inference) |

Bucket `mlflow` chứa artifact của MLflow (model, config, ...).

## 3. Thiết kế ML

**Pipeline feature nằm trong model.** `build_pipeline()` trong `spark_jobs/ml/model_utils.py` tạo:

```
SQLTransformer (cast numeric->double, categorical->string)
 -> Imputer (median) cho cột số
 -> StringIndexer(handleInvalid=keep) -> OneHotEncoder cho cột phân loại
 -> VectorAssembler -> Estimator (RF / GBT / LogReg / LinReg)
 -> IndexToString (classification: trả về nhãn gốc ở cột predicted_label)
```

Vì mọi bước tiền xử lý đều nằm trong `PipelineModel`, batch và stream inference chỉ cần gọi
`model.transform(df)`, không bị lệch giữa lúc train và lúc serve (training/serving skew).

**Dùng lại code feature.** Streaming inference gọi đúng `silver_transform.transform()` và
`gold_features.build_features()` mà ETL dùng. Đó là lý do hai hàm này phải **stateless** (xử lý từng dòng).

**Model lifecycle (MLflow).**
1. `train.py` log params, metrics và `pipeline_config.yaml` vào experiment `ml.experiment_name`.
2. Lưu native model ra `s3a://lakehouse/models/...` và gắn tag `model_path` cho run.
3. `mlflow.spark.log_model(..., registered_model_name=...)` tạo version mới trong Registry.
4. Nếu `primary_metric` tốt hơn version đang giữ alias `@champion` thì chuyển alias sang version mới.
   Có thể ép bằng `--force-promote`.
5. Khi inference, model được chọn theo thứ tự: `--model-version` > alias `@champion` > run tốt nhất trong experiment.

## 4. Output schema của prediction

| Cột | Ý nghĩa |
|---|---|
| `record_id` | giá trị `ml.id_col` |
| *passthrough cols* | các cột trong `inference.passthrough_cols` |
| `prediction` | output số của model (với classification là index của lớp) |
| `predicted_label` | nhãn gốc (chỉ có với classification) |
| `confidence` | xác suất của lớp được dự đoán (chỉ có với classification) |
| `actual_label` | nhãn thật, nếu dữ liệu có cột label (dùng để theo dõi accuracy online) |
| `model_name`, `model_version`, `run_id` | model nào đã sinh ra prediction này |
| `predicted_at`, `inference_mode`, `micro_batch_id` | metadata |

Ví dụ theo dõi accuracy của streaming inference theo thời gian:

```sql
SELECT date_trunc('minute', predicted_at) AS minute,
       count(*) AS n,
       avg((predicted_label = actual_label)::int) AS accuracy
FROM ml.predictions_stream
GROUP BY 1 ORDER BY 1 DESC;
```

## 5. Tài nguyên

Spark standalone: 1 master, 1 worker (`SPARK_WORKER_CORES=3`, `SPARK_WORKER_MEMORY=3g`).
Mỗi app được cấp tối đa 2 core (`spark.cores.max`), nên stream inference và batch job có thể chạy cùng lúc.
Tăng/giảm các thông số này trong `.env` và `docker/spark/spark-defaults.conf`.
