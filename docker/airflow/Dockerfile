FROM apache/airflow:2.10.5-python3.11

# Docker CLI: DAG tasks run `docker exec spark-master spark-submit ...`
# so all Spark/Java dependencies live only in the Spark image.
USER root
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker
USER airflow
