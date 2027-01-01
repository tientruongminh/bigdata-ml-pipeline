# ==== Big Data ML Pipeline - lệnh tắt (Linux/macOS/WSL/Git Bash có `make`) ====
# Windows không có make: xem bảng lệnh tương đương trong README.md

COMPOSE      := docker compose
SPARK_SUBMIT := docker exec spark-master spark-submit /opt/project/spark_jobs
PSQL         := docker exec -it postgres psql -U admin -d warehouse

.PHONY: help env build up down clean ps logs sample-data produce produce-loop test test-fast lint \
        bronze bronze-stream silver gold warehouse etl train train-force \
        batch-inference stream-inference stream-catchup ml all psql topics predictions

help:            ## Liệt kê các lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n",$$1,$$2}'

env:             ## Tạo .env từ .env.example (nếu chưa có)
	@test -f .env || cp .env.example .env && echo ".env ready"

# ---------------------------------------------------------------- stack
build: env       ## Build toàn bộ Docker images
	$(COMPOSE) --profile tools build

up: env          ## Khởi động toàn bộ stack
	$(COMPOSE) up -d
	@echo "Airflow  http://localhost:8080 | Kafka UI http://localhost:8082 | Spark http://localhost:9090"
	@echo "MinIO    http://localhost:9001 | MLflow   http://localhost:5000"

down:            ## Dừng stack (giữ dữ liệu)
	$(COMPOSE) down

clean:           ## Dừng stack + XOÁ toàn bộ dữ liệu (volumes)
	$(COMPOSE) --profile tools down -v

ps:              ## Trạng thái container
	$(COMPOSE) ps

logs:            ## Xem log (vd: make logs s=spark-master)
	$(COMPOSE) logs -f --tail=200 $(s)

# ---------------------------------------------------------------- data in
sample-data:     ## Sinh dataset mẫu data/raw/sample_churn.csv
	$(COMPOSE) run --rm -T producer python scripts/generate_sample_data.py

produce:         ## Stream file DATASET_FILE vào Kafka (một lượt)
	$(COMPOSE) run --rm -T producer python -m producer.producer $(args)

produce-loop:    ## Stream liên tục (lặp lại file) - dùng để demo real-time inference
	$(COMPOSE) run --rm -T producer python -m producer.producer --loop --add-event-time $(args)

# ---------------------------------------------------------------- ETL
bronze:          ## Kafka -> Bronze (availableNow)
	$(SPARK_SUBMIT)/etl/bronze_ingest.py

bronze-stream:   ## Kafka -> Bronze chạy liên tục
	docker exec -it spark-master spark-submit /opt/project/spark_jobs/etl/bronze_ingest.py --continuous

silver:          ## Bronze -> Silver
	$(SPARK_SUBMIT)/etl/silver_transform.py

gold:            ## Silver -> Gold (features)
	$(SPARK_SUBMIT)/etl/gold_features.py

warehouse:       ## Export bảng lakehouse -> PostgreSQL
	$(SPARK_SUBMIT)/etl/export_warehouse.py

etl: bronze silver gold warehouse   ## Chạy toàn bộ ETL

# ---------------------------------------------------------------- ML
train:           ## Train + log MLflow + register + auto-promote
	$(SPARK_SUBMIT)/ml/train.py

train-force:     ## Train và luôn promote lên @champion
	$(SPARK_SUBMIT)/ml/train.py --force-promote

batch-inference: ## Score bảng gold bằng model @champion -> ml.predictions_batch
	$(SPARK_SUBMIT)/ml/batch_inference.py

stream-inference: ## Real-time inference Kafka -> ml.predictions_stream + topic predictions (Ctrl+C để dừng)
	docker exec -it spark-master spark-submit /opt/project/spark_jobs/ml/stream_inference.py $(args)

stream-catchup:  ## Score các event Kafka chưa score rồi dừng
	$(SPARK_SUBMIT)/ml/stream_inference.py --available-now --starting-offsets earliest

ml: train batch-inference            ## Train + batch inference

all: etl ml                          ## ETL + ML end-to-end

# ---------------------------------------------------------------- inspect
psql:            ## Mở psql vào warehouse
	$(PSQL)

predictions:     ## Xem 10 prediction mới nhất
	docker exec postgres psql -U admin -d warehouse -c "SELECT * FROM ml.predictions_stream ORDER BY predicted_at DESC LIMIT 10;" \
	  || docker exec postgres psql -U admin -d warehouse -c "SELECT * FROM ml.predictions_batch ORDER BY predicted_at DESC LIMIT 10;"

topics:          ## Liệt kê Kafka topics
	docker exec kafka kafka-topics --bootstrap-server kafka:29092 --list

# ---------------------------------------------------------------- dev
test:            ## Chạy toàn bộ test (cần: pip install -r requirements-dev.txt, Java 17)
	pytest

test-fast:       ## Chỉ test pure-Python (không cần Java/Spark)
	pytest -m "not spark and not airflow"

lint:            ## ruff
	ruff check .
