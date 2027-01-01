-- Chạy 1 lần khi volume postgres được tạo lần đầu.
-- POSTGRES_DB (mặc định: warehouse) đã được tạo sẵn bởi image postgres.
-- Bảng dữ liệu KHÔNG tạo ở đây: Spark JDBC tự tạo bảng khi ghi.

CREATE DATABASE airflow;
CREATE DATABASE mlflow;

-- Schema cho output ML (predictions) trong warehouse
\connect warehouse
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS analytics;
