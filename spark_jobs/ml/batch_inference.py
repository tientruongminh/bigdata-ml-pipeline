"""BATCH INFERENCE: score a lakehouse table with the champion model.

Output:
  * PostgreSQL  -> inference.batch_output_table   (default ml.predictions_batch, append)
  * Delta       -> s3a://<bucket>/predictions/batch (append)

    spark-submit spark_jobs/ml/batch_inference.py
    spark-submit spark_jobs/ml/batch_inference.py --model-version 3
"""
import argparse
import logging

from pyspark.sql import functions as F

from spark_jobs.common.config import load_config
from spark_jobs.common.lakehouse import read_table, write_postgres, write_table
from spark_jobs.common.spark_session import get_spark
from spark_jobs.ml.model_utils import load_model_for_inference, prediction_output

log = logging.getLogger("batch_inference")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-version", default=None)
    args = ap.parse_args()

    cfg = load_config()
    inf = cfg["inference"]
    spark = get_spark("ml_batch_inference")

    model, meta = load_model_for_inference(spark, cfg, args.model_version)
    source = read_table(spark, inf["batch_source_layer"], inf["batch_source_table"])

    out = (prediction_output(model.transform(source), cfg, meta)
           .withColumn("inference_mode", F.lit("batch")))
    out.cache()
    write_postgres(out, inf["batch_output_table"], mode="append")
    write_table(out, "predictions", "batch", mode="append")
    log.info("scored %d rows with %s v%s", out.count(), meta["model_name"], meta["model_version"])


if __name__ == "__main__":
    main()
