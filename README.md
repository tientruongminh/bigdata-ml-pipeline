# Big Data Streaming → ML Pipeline

Pipeline dữ liệu lớn end-to-end: **streaming ingest → lakehouse (Bronze/Silver/Gold) → train model → inference (batch + real-time)**.
Toàn bộ chạy trong Docker.

Thiết kế dựa trên stack của [huyentranq/Streaming-Data-pipeline](https://github.com/huyentranq/Streaming-Data-pipeline)
(Kafka, Spark Streaming, Delta Lake, MinIO, PostgreSQL, Airflow). Điểm khác: **bước cuối là train/inference model ML**
(Spark MLlib + MLflow) thay cho dashboard Power BI.

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Message broker | Apache Kafka 7.5 (Confluent) + Zookeeper, Kafka UI | Nhận dữ liệu streaming |
| Xử lý | Apache Spark 3.5.3 (Structured Streaming + MLlib) | Ingest, ETL, train, inference |
| Data lake | MinIO (S3) + Delta Lake 3.2 | Lưu Bronze / Silver / Gold / models / predictions |
| Warehouse | PostgreSQL 16 | Bảng analytics + bảng prediction |
| ML platform | MLflow 2.16 | Experiment tracking + Model Registry (`@champion`) |
| Orchestration | Apache Airflow 2.10 | DAG ETL / train / inference |
| Hạ tầng | Docker Compose, Makefile / PowerShell script | Chạy mọi thứ bằng 1 lệnh |

---

## 1. Kiến trúc

```mermaid
flowchart LR
    F[(Dataset file<br/>data/raw)] --> P[Producer] --> K[(Kafka<br/>raw_events)]
    K -->|Structured Streaming| B[Bronze<br/>raw JSON]
    B --> S[Silver<br/>clean + dedup] --> G[Gold<br/>features]
    G --> T[Train<br/>Spark MLlib] --> M[(MLflow Registry<br/>@champion)]
    M --> BI[Batch inference]
    M --> SI[Streaming inference]
    K -->|real-time| SI
    BI --> PG[(PostgreSQL<br/>ml.predictions_batch)]
    SI --> PG2[(PostgreSQL<br/>ml.predictions_stream)]
    SI --> KP[(Kafka<br/>predictions)]
    G -->|export| PGA[(PostgreSQL<br/>analytics.*)]
    AF{{Airflow}} -.-> B & S & G & T & BI
```

Chi tiết (layout MinIO, thiết kế ML pipeline, schema output): xem [docs/architecture.md](docs/architecture.md).

---

## 2. Cấu trúc thư mục

```
.
├── docker-compose.yml          # toàn bộ stack (1 file, 1 network "bigdata")
├── .env.example                # biến môi trường: copy thành .env
├── Makefile                    # lệnh tắt (Linux/macOS/WSL)
├── configs/
│   └── pipeline.yaml           # ⭐ cấu hình dataset + ML (tên bảng, label, features, thuật toán...)
├── data/raw/                   # ⭐ đặt file dataset của bạn ở đây
├── producer/
│   └── producer.py             # đọc file và đẩy từng dòng vào Kafka dưới dạng JSON
├── spark_jobs/
│   ├── common/                 # SparkSession, config, đọc/ghi Delta + Postgres, Kafka
│   ├── etl/
│   │   ├── bronze_ingest.py    # Kafka -> Bronze (generic, không cần sửa)
│   │   ├── silver_transform.py # ⭐ TODO: transform(df) = làm sạch dữ liệu
│   │   ├── gold_features.py    # ⭐ TODO: build_features(df) = feature engineering
│   │   └── export_warehouse.py # lakehouse -> PostgreSQL
│   └── ml/
│       ├── model_utils.py      # pipeline feature, estimator, metrics, load model từ MLflow
│       ├── train.py            # train + log + register + auto-promote @champion
│       ├── batch_inference.py  # score bảng gold -> Postgres + Delta
│       └── stream_inference.py # Kafka -> model -> Postgres + Kafka + Delta (real-time)
├── airflow/dags/               # etl_lakehouse, ml_training, ml_inference, full_pipeline
├── docker/                     # Dockerfile của spark, airflow, mlflow, producer + init.sql của postgres
├── scripts/
│   ├── generate_sample_data.py # sinh dataset mẫu (churn) để chạy thử
│   ├── ci_smoke_spark.py       # smoke test chạy bên trong Spark image (CI)
│   └── run.ps1                 # lệnh tắt cho Windows PowerShell (thay Makefile)
├── tests/                      # pytest: producer, config, ETL, ML, e2e local, DAGs
├── .github/workflows/          # ci.yml (mỗi push) + e2e.yml (full Docker stack, chạy tay/hằng đêm)
├── pyproject.toml              # cấu hình pytest + ruff
├── requirements-dev.txt
└── docs/architecture.md
```

Các file đánh dấu ⭐ là chỗ bạn cần chỉnh khi dùng dataset riêng.

---

## 3. Yêu cầu

- **Docker Desktop** (Windows/macOS) hoặc Docker Engine + Compose v2 (Linux)
- Cấp cho Docker **tối thiểu 8 GB RAM**, khuyến nghị 10–12 GB, và 4 CPU
- Khoảng 10 GB ổ đĩa trống cho images
- *(Tuỳ chọn)* `make`. Trên Windows dùng `scripts/run.ps1` thay thế.

Không cần cài Python, Java hay Spark trên máy: mọi thứ chạy trong container.

---

## 4. Quick start: chạy thử với dataset mẫu

```bash
# 1. Clone
git clone <url-repo-của-bạn> bigdata-ml-pipeline
cd bigdata-ml-pipeline

# 2. Tạo file môi trường
cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env

# 3. Build images (lần đầu mất ~5-10 phút) và khởi động stack
make build
make up

# 4. Kiểm tra: mọi service "running/healthy", riêng airflow-init và minio-init là "exited (0)"
make ps
```

Trên **Windows PowerShell** (không có make), thay `make <lệnh>` bằng `.\scripts\run.ps1 <lệnh>`:

```powershell
.\scripts\run.ps1 build
.\scripts\run.ps1 up
```

> Nếu PowerShell chặn script: `Set-ExecutionPolicy -Scope Process Bypass`

### Chạy pipeline end-to-end

```bash
make sample-data        # sinh data/raw/sample_churn.csv (20k dòng)
make produce            # đẩy toàn bộ file vào Kafka topic raw_events
make etl                # Bronze -> Silver -> Gold -> PostgreSQL
make train              # train RandomForest, log MLflow, register + promote @champion
make batch-inference    # score bảng gold -> ml.predictions_batch
make predictions        # xem kết quả
```

Hoặc chạy qua **Airflow**: vào http://localhost:8080 (airflow / airflow), bật (unpause) DAG `full_pipeline` rồi bấm ▶ Trigger.

### Demo inference real-time

Mở 2 terminal:

```bash
# Terminal 1: job streaming inference chạy liên tục (Ctrl+C để dừng)
make stream-inference

# Terminal 2: producer bắn dữ liệu liên tục
make produce-loop
```

Kết quả được ghi vào:
- PostgreSQL `ml.predictions_stream` (`make predictions`)
- Kafka topic `predictions` (xem trên Kafka UI http://localhost:8082)
- Delta `s3a://lakehouse/predictions/stream`

### Giao diện web

| Service | URL | Đăng nhập |
|---|---|---|
| Airflow | http://localhost:8080 | `airflow` / `airflow` |
| MLflow | http://localhost:5000 | – |
| Kafka UI | http://localhost:8082 | – |
| Spark Master | http://localhost:9090 | – |
| Spark app (khi job đang chạy) | http://localhost:4040 | – |
| MinIO Console | http://localhost:9001 | `minio` / `minio123` |
| PostgreSQL | `localhost:5432`, db `warehouse` | `admin` / `admin` |

---

## 5. Dùng dataset của bạn

Chỉ cần sửa 4 chỗ, không phải động vào hạ tầng:

**① Đặt file vào `data/raw/`** rồi sửa `.env`:
```dotenv
DATASET_FILE=my_dataset.csv        # .csv | .json/.jsonl | .parquet
PRODUCER_KEY_COLUMN=customer_id    # cột làm Kafka key (có thể để trống)
```

**② Silver: làm sạch dữ liệu** trong `spark_jobs/etl/silver_transform.py` → hàm `transform(df)`.
Schema JSON được Spark tự suy luận. Nếu muốn cố định schema, đặt `lakehouse.raw_schema_file` trong `pipeline.yaml`.

**③ Gold: feature engineering** trong `spark_jobs/etl/gold_features.py` → hàm `build_features(df)`.

> Hai hàm trên phải **stateless** (xử lý từng dòng: cast, filter, withColumn...), vì streaming inference
> dùng lại đúng hai hàm này để feature lúc inference giống hệt lúc train.

**④ Cấu hình ML** trong `configs/pipeline.yaml`:
```yaml
lakehouse:
  dedup_keys: [customer_id]
ml:
  task: classification           # hoặc regression
  label_col: is_fraud
  id_col: transaction_id
  categorical_cols: [merchant_type, country]
  numeric_cols: []               # [] = tự lấy mọi cột số
  exclude_cols: [ingest_time]
  algorithm: gbt                 # logistic_regression | random_forest | gbt | linear_regression
  params: {maxIter: 50, maxDepth: 6}
  primary_metric: areaUnderROC   # metric dùng để quyết định promote @champion
```

Chạy lại từ đầu với dữ liệu mới:
```bash
make clean && make up           # XOÁ toàn bộ dữ liệu cũ (Kafka, MinIO, Postgres, MLflow)
make produce && make all
```

---

## 6. Bảng lệnh

| Make | PowerShell | Mô tả |
|---|---|---|
| `make build` | `.\scripts\run.ps1 build` | Build images |
| `make up` / `make down` | `up` / `down` | Bật / tắt stack (giữ dữ liệu) |
| `make clean` | `clean` | Tắt + **xoá** volumes |
| `make sample-data` | `sample-data` | Sinh dataset mẫu |
| `make produce args="--limit 5000"` | `produce --limit 5000` | Stream file vào Kafka |
| `make produce-loop` | `produce-loop` | Stream lặp vô hạn (demo real-time) |
| `make bronze` / `silver` / `gold` / `warehouse` | tương tự | Từng bước ETL |
| `make etl` | `etl` | Toàn bộ ETL |
| `make train` / `make train-force` | `train` / `train --force-promote` | Train (+ ép promote) |
| `make batch-inference` | `batch-inference` | Batch scoring |
| `make stream-inference` | `stream-inference` | Real-time scoring (chạy liên tục) |
| `make stream-catchup` | `stream-catchup` | Score các event chưa xử lý rồi dừng |
| `make all` | `all` | ETL + train + batch inference |
| `make psql` | `psql` | Mở psql vào warehouse |
| `make topics` | `topics` | Liệt kê Kafka topics |
| `make logs s=spark-master` | `docker compose logs -f spark-master` | Xem log service |

Tham số producer: `--file`, `--topic`, `--batch-size`, `--interval`, `--limit`, `--skip`, `--loop`, `--add-event-time`.
Ví dụ: train trên 80% dữ liệu đầu, rồi stream 20% còn lại để inference:
```bash
make produce args="--limit 16000"      # -> etl + train
make stream-inference                   # terminal khác
make produce args="--skip 16000"
```

### Airflow DAGs

| DAG | Tasks |
|---|---|
| `etl_lakehouse` | bronze_ingest → silver_transform → gold_features → export_warehouse |
| `ml_training` | train_and_register (param `force_promote`) |
| `ml_inference` | batch_inference → stream_catch_up |
| `full_pipeline` | bronze → silver → gold → (export_warehouse, train) → batch_inference |

Tất cả DAG đều `schedule=None` (chạy tay). Muốn chạy định kỳ thì sửa `schedule="@hourly"` trong file DAG.
Các task chạy bằng `docker exec spark-master spark-submit ...`, nên Airflow cần mount `/var/run/docker.sock` (đã cấu hình sẵn).

---

## 7. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| Container bị `Exited (137)` | Thiếu RAM. Tăng RAM cho Docker Desktop, hoặc giảm `SPARK_WORKER_MEMORY` trong `.env` |
| Job Spark đứng ở `WAITING` | Worker hết core: đang có job khác (vd. stream-inference) chiếm. Dừng job đó hoặc tăng `SPARK_WORKER_CORES` |
| `No saved schema at s3a://...` khi stream inference | Chạy `make silver` trước (job silver lưu schema) |
| `No trained model found` | Chạy `make train` trước |
| Task Airflow lỗi `permission denied` hoặc `Cannot connect to the Docker daemon` | Airflow cần `/var/run/docker.sock`. Trên Docker Desktop (Windows/macOS) socket này có sẵn; macOS cần bật *Settings → Advanced → Allow the default Docker socket*. Airflow chạy `user: 0:0` để đọc được socket |
| Port bị chiếm (8080, 5432, 9000...) | Đổi port bên trái trong `docker-compose.yml` (vd. `"18080:8080"`) |
| Đổi dataset mà Silver vẫn ra schema cũ | Schema đã lưu được ghi đè mỗi lần chạy silver. Nếu đổi cấu trúc lớn thì nên `make clean` để xoá checkpoint và bảng cũ |
| Pull image `minio/minio` thất bại | Đổi tag MinIO trong `docker-compose.yml` sang một tag còn trên Docker Hub |

---

## 8. Test & CI

Test **không cần Docker**: lakehouse được trỏ vào thư mục tạm (`LAKEHOUSE_ROOT`), MLflow dùng file store local,
còn Kafka và Postgres được giả lập.

| Nhóm (marker) | Nội dung | Cần |
|---|---|---|
| *(không marker)* | producer (đọc file, NaN→null, skip/limit/key), validate `pipeline.yaml` | Python |
| `spark` | bronze schema, suy luận schema JSON, dedup, Delta read/write, 7 tổ hợp task×thuật toán, category lạ/null, output schema, stream scoring | + Java 17, pyspark |
| `integration` | chạy `main()` thật: bronze → silver → gold → train (MLflow registry, promote) → batch inference → stream scoring | + mlflow-skinny |
| `airflow` | 4 DAG parse không lỗi, đúng thứ tự task, script được gọi có tồn tại | + apache-airflow |

```bash
pip install -r requirements-dev.txt     # Python 3.10/3.11, cần Java 17 cho test spark
pytest -m "not spark and not airflow"   # nhanh, chỉ cần Python
pytest -m spark                         # ETL + ML + e2e local
ruff check .
```

> Trên Windows (không dùng WSL), các test ghi file qua Hadoop (Delta, checkpoint, e2e local) sẽ được **skip** vì cần
> `winutils.exe`. CI trên Linux vẫn chạy đủ. Muốn chạy đủ trên máy, dùng WSL hoặc chạy trong container.

**GitHub Actions**
- `ci.yml` chạy ở mỗi push/PR:
  - lint (ruff), `docker compose config`, kiểm tra các image được pin vẫn pull được
  - unit tests, Spark tests, Airflow DAG tests
  - build 4 image, kèm smoke test bên trong Spark image (jars Kafka/S3A/Delta/Postgres, Delta, MLlib, MLflow)
- `e2e.yml` chạy tay (*Actions → E2E → Run workflow*) hoặc hằng đêm. Nó bật toàn bộ stack trên runner rồi chạy
  sample data → Kafka → ETL → train → batch + stream inference → Airflow `dags test`, và kiểm tra số dòng trong PostgreSQL.

---

## 9. Giới hạn & hướng mở rộng

- Single-node (1 broker Kafka, 1 Spark worker), chỉ phù hợp dev/đồ án. Credentials mặc định, không bật TLS.
- Silver/Gold dùng `overwrite` toàn bảng cho đơn giản. Có thể nâng cấp lên `MERGE INTO` (Delta) để xử lý incremental.
- Hướng mở rộng:
  - Hyperparameter tuning bằng `CrossValidator`
  - Giám sát data drift trên `ml.predictions_stream`
  - Serving REST (MLflow pyfunc / FastAPI)
  - Great Expectations cho data quality
  - CI chạy unit test cho `transform()` / `build_features()`
