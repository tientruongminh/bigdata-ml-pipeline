"""Smoke test run INSIDE the Spark image (CI): jars, Delta, JSON parsing, MLlib, MLflow import.

    docker run --rm -v "$PWD:/opt/project" bigdata-ml/spark:3.5.3 \
        spark-submit --master "local[1]" /opt/project/scripts/ci_smoke_spark.py
"""
import importlib
import json
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("ci-smoke").getOrCreate()
jvm = spark.sparkContext._jvm

# 1. extra jars are on the classpath
for cls in ("org.apache.spark.sql.kafka010.KafkaSourceProvider",
            "org.apache.hadoop.fs.s3a.S3AFileSystem",
            "io.delta.tables.DeltaTable",
            "org.postgresql.Driver"):
    jvm.java.lang.Class.forName(cls)
    print("class ok:", cls)

# 2. Delta write/read (extensions from spark-defaults.conf)
df = spark.createDataFrame([(json.dumps({"id": i, "x": i * 1.5, "c": "a" if i % 2 else "b"}),) for i in range(50)],
                           "value string")
df.write.format("delta").mode("overwrite").save("/tmp/ci_delta")
assert spark.read.format("delta").load("/tmp/ci_delta").count() == 50
print("delta ok")

# 3. project code: schema inference + ML pipeline
sys.path.insert(0, "/opt/project")
from spark_jobs.etl.silver_transform import infer_json_schema, parse_json  # noqa: E402
from spark_jobs.ml.model_utils import LABEL, build_pipeline  # noqa: E402

parsed = parse_json(df, infer_json_schema(spark, df)).withColumn(LABEL, (F.col("id") % 2).cast("double"))
ml = {"task": "classification", "algorithm": "random_forest", "params": {"numTrees": 5}}
model = build_pipeline(ml, ["x"], ["c"]).fit(parsed)
assert model.transform(parsed).count() == 50
print("mllib ok")

# 4. driver python libs
for mod in ("mlflow", "mlflow.spark", "yaml", "numpy", "pandas"):
    importlib.import_module(mod)
print("python libs ok")
spark.stop()
print("SMOKE OK")
