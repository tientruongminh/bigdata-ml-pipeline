# Spark 3.5.3 + Kafka connector + Delta Lake 3.2 + S3A (MinIO) + PostgreSQL JDBC + MLflow client
ARG SPARK_IMAGE=spark:3.5.3-scala2.12-java17-python3-ubuntu
FROM ${SPARK_IMAGE}

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

# ---- Extra jars (baked in so no internet/ivy is needed at spark-submit time) ----
ARG MAVEN=https://repo1.maven.org/maven2
RUN set -eux; cd /opt/spark/jars; \
    for jar in \
      org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.3/spark-sql-kafka-0-10_2.12-3.5.3.jar \
      org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.3/spark-token-provider-kafka-0-10_2.12-3.5.3.jar \
      org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar \
      org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar \
      io/delta/delta-spark_2.12/3.2.0/delta-spark_2.12-3.2.0.jar \
      io/delta/delta-storage/3.2.0/delta-storage-3.2.0.jar \
      org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar \
      com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar \
      org/postgresql/postgresql/42.7.3/postgresql-42.7.3.jar ; \
    do curl -fsSLO "${MAVEN}/${jar}"; done

# ---- Python libs for the driver (MLflow client, YAML config, numpy for pyspark.ml) ----
COPY docker/spark/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

COPY docker/spark/spark-defaults.conf /opt/spark/conf/spark-defaults.conf

RUN mkdir -p /opt/project && chown -R spark:spark /opt/project /opt/spark/work-dir
ENV PATH="/opt/spark/bin:${PATH}" \
    PYTHONPATH=/opt/project

USER spark
WORKDIR /opt/project
