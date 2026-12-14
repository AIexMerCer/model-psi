# -*- coding: utf-8 -*-
"""
PySpark Quarterly KS & AUC Production Hive Job
----------------------------------------------
1. Read [proj_no, pre_project_no, apply_date, y_controller_model, model_controller_score]
   from Hive partitioned table msyz_ads.ads_xw_strategy_summary_a_d (WHERE pt = '{pt}').
2. Compute quarterly (apply_date -> YYYY-QN) KS and AUC under scorecard parameters
   (Base=600, PDO=-60), excluding grey samples (y=0.5) from KS/AUC while retaining
   sample monitoring counts.
3. Write results to Hive partitioned table msyz_ads.ads_xw_model_ks_auc (PARTITION pt='{pt}').

Allowed standard/open-source libraries ONLY:
pyspark, pandas, numpy, sys, getopt, logging, base64, datetime.
"""

import base64
import getopt
import logging
import sys
from datetime import datetime

import numpy as np
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType

SOURCE_TABLE_DEFAULT = "msyz_ads.ads_xw_strategy_summary_a_d"
TARGET_TABLE_DEFAULT = "msyz_ads.ads_xw_model_ks_auc"


def setup_logger(name="spark_ks_auc_job"):
    """Configure console logger with timestamped output."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def validate_safe_identifier(value, field_name):
    """Validate Hive table identifier contains only safe characters."""
    if not value:
        raise ValueError(f"Parameter '{field_name}' must not be empty.")
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
    for ch in value:
        if ch not in allowed_chars:
            raise ValueError(
                f"Parameter '{field_name}' contains unsupported character: {ch!r}"
            )
    return value


def validate_pt(pt_value):
    """Validate partition string {pt} contains only safe characters."""
    if not pt_value:
        raise ValueError("Partition parameter '--pt' (-p) is required.")
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    for ch in pt_value:
        if ch not in allowed_chars:
            raise ValueError(
                f"Partition '--pt' contains unsupported character: {ch!r}"
            )
    return pt_value


def decode_b64_params(encoded_str):
    """Decode Base64 key=value lines into a configuration dict."""
    decoded = base64.b64decode(encoded_str.encode("utf-8")).decode("utf-8")
    parsed = {}
    for raw_line in decoded.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        parsed[k.strip()] = v.strip()
    return parsed


def print_usage():
    """Print command-line usage summary."""
    usage_text = (
        "Usage: spark_ks_auc_job.py -p <pt> [options]\n"
        "Options:\n"
        "  -h, --help                Show this help message and exit\n"
        "  -p, --pt=<pt>             Hive partition value {pt} (required)\n"
        "  -n, --model_name=<name>   Model name (default: xw_controller_model)\n"
        "  -v, --model_version=<ver> Model version (default: v1.0)\n"
        "  -b, --base_score=<score>  Scorecard base score (default: 600.0)\n"
        "  -d, --pdo=<pdo>           Points to Double the Odds (default: -60.0)\n"
        "      --source_table=<tbl>  Source Hive table name\n"
        "      --target_table=<tbl>  Target Hive table name\n"
        "      --params_b64=<b64>    Base64-encoded key=value config string\n"
    )
    print(usage_text)


def parse_cli_args(argv):
    """Parse CLI arguments using getopt and validate required options."""
    config = {
        "pt": "",
        "model_name": "xw_controller_model",
        "model_version": "v1.0",
        "base_score": 600.0,
        "pdo": -60.0,
        "source_table": SOURCE_TABLE_DEFAULT,
        "target_table": TARGET_TABLE_DEFAULT,
    }

    short_opts = "hp:n:v:b:d:"
    long_opts = [
        "help",
        "pt=",
        "model_name=",
        "model_version=",
        "base_score=",
        "pdo=",
        "source_table=",
        "target_table=",
        "params_b64=",
    ]

    opts, _ = getopt.getopt(argv, short_opts, long_opts)

    cli_overrides = {}
    b64_payload = None
    for opt, val in opts:
        if opt in ("-h", "--help"):
            print_usage()
            sys.exit(0)
        elif opt == "--params_b64":
            b64_payload = val
        elif opt in ("-p", "--pt"):
            cli_overrides["pt"] = val.strip()
        elif opt in ("-n", "--model_name"):
            cli_overrides["model_name"] = val.strip()
        elif opt in ("-v", "--model_version"):
            cli_overrides["model_version"] = val.strip()
        elif opt in ("-b", "--base_score"):
            cli_overrides["base_score"] = float(val.strip())
        elif opt in ("-d", "--pdo"):
            cli_overrides["pdo"] = float(val.strip())
        elif opt == "--source_table":
            cli_overrides["source_table"] = val.strip()
        elif opt == "--target_table":
            cli_overrides["target_table"] = val.strip()

    if b64_payload:
        b64_cfg = decode_b64_params(b64_payload)
        for k, v in b64_cfg.items():
            if k in ("base_score", "pdo"):
                config[k] = float(v)
            elif k in config:
                config[k] = v

    for k, v in cli_overrides.items():
        config[k] = v

    config["pt"] = validate_pt(config["pt"])
    if config["pdo"] == 0.0:
        raise ValueError("Parameter 'pdo' must not be 0.")
    validate_safe_identifier(config["source_table"], "source_table")
    validate_safe_identifier(config["target_table"], "target_table")
    return config


def init_spark(app_name="ads_xw_model_ks_auc_job"):
    """Initialize SparkSession with Hive support and dynamic partition overwrite."""
    spark = (
        SparkSession.builder.appName(app_name)
        .enableHiveSupport()
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("hive.exec.dynamic.partition", "true")
        .config("hive.exec.dynamic.partition.mode", "nonstrict")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_hive_source(spark, source_table, pt, logger):
    """Read required columns from source Hive table filtered by partition pt."""
    query_sql = (
        "SELECT proj_no, pre_project_no, apply_date, "
        "y_controller_model, model_controller_score "
        f"FROM {source_table} "
        f"WHERE pt = '{pt}'"
    )
    logger.info("Reading Hive source: %s", query_sql)
    return spark.sql(query_sql)


def compute_quarterly_ks_auc(
    df_raw,
    model_name,
    model_version,
    pt,
    base_score=600.0,
    pdo=-60.0,
    etl_time=None,
):
    """
    Compute quarterly KS and AUC using pure Catalyst DataFrame & Window operations.

    Scorecard mapping:
      score = base_score + (pdo / ln(2)) * ln(odds_bad)
      => risk_score = ln(odds_bad) = (score - base_score) * ln(2) / pdo
      With pdo = -60 < 0, lower model_controller_score yields higher risk_score.
    Grey samples (y_controller_model == 0.5) are counted in grey_cnt/total_cnt
    and excluded from KS/AUC computation.
    """
    if etl_time is None:
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    ln2 = float(np.log(2.0))

    df_parsed = (
        df_raw.withColumn("_apply_str", F.trim(F.col("apply_date").cast(StringType())))
        .withColumn(
            "apply_dt",
            F.when(
                F.col("_apply_str").rlike(r"^\d{4}-\d{2}-\d{2}"),
                F.to_date(F.substring(F.col("_apply_str"), 1, 10), "yyyy-MM-dd"),
            )
            .when(
                F.col("_apply_str").rlike(r"^\d{8}$"),
                F.to_date(F.col("_apply_str"), "yyyyMMdd"),
            )
            .otherwise(F.lit(None).cast("date")),
        )
        .withColumn("y_val", F.col("y_controller_model").cast(DoubleType()))
        .withColumn("score_val", F.col("model_controller_score").cast(DoubleType()))
    )

    df_valid = df_parsed.filter(
        F.col("apply_dt").isNotNull()
        & F.col("score_val").isNotNull()
        & (~F.isnan(F.col("score_val")))
        & F.col("y_val").isin(0.0, 0.5, 1.0)
    ).withColumn(
        "obs_date",
        F.concat(
            F.year(F.col("apply_dt")).cast(StringType()),
            F.lit("-Q"),
            F.quarter(F.col("apply_dt")).cast(StringType()),
        ),
    )

    df_stats = (
        df_valid.groupBy("obs_date")
        .agg(
            F.count(F.lit(1)).cast(LongType()).alias("total_cnt"),
            F.sum(F.when(F.col("y_val") == 0.0, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("good_cnt"),
            F.sum(F.when(F.col("y_val") == 1.0, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("bad_cnt"),
            F.sum(F.when(F.col("y_val") == 0.5, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("grey_cnt"),
            F.avg(
                F.when(F.col("y_val").isin(0.0, 1.0), F.col("score_val"))
            ).alias("_avg_score_raw"),
        )
        .withColumn(
            "bad_rate",
            F.when(
                (F.col("good_cnt") + F.col("bad_cnt")) > 0,
                F.round(
                    F.col("bad_cnt").cast(DoubleType())
                    / (F.col("good_cnt") + F.col("bad_cnt")).cast(DoubleType()),
                    6,
                ),
            ).otherwise(F.lit(None).cast(DoubleType())),
        )
        .withColumn(
            "avg_score",
            F.when(
                F.col("_avg_score_raw").isNotNull(),
                F.round(F.col("_avg_score_raw"), 2),
            ).otherwise(F.lit(None).cast(DoubleType())),
        )
        .drop("_avg_score_raw")
    )

    # Exclude grey samples (y=0.5) and map scorecard score to bad log-odds
    df_binary = df_valid.filter(F.col("y_val").isin(0.0, 1.0)).withColumn(
        "risk_score",
        (F.col("score_val") - F.lit(float(base_score)))
        * F.lit(ln2)
        / F.lit(float(pdo)),
    )

    # Aggregate counts per unique (obs_date, risk_score) for exact tie handling
    df_grouped_score = df_binary.groupBy("obs_date", "risk_score").agg(
        F.sum(F.when(F.col("y_val") == 1.0, F.lit(1)).otherwise(F.lit(0)))
        .cast(LongType())
        .alias("b_cnt"),
        F.sum(F.when(F.col("y_val") == 0.0, F.lit(1)).otherwise(F.lit(0)))
        .cast(LongType())
        .alias("g_cnt"),
    )

    w_cum = (
        Window.partitionBy("obs_date")
        .orderBy(F.col("risk_score").desc())
        .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    w_all = Window.partitionBy("obs_date")

    df_curve = (
        df_grouped_score.withColumn("cum_b", F.sum("b_cnt").over(w_cum))
        .withColumn("cum_g", F.sum("g_cnt").over(w_cum))
        .withColumn("prev_cum_b", F.col("cum_b") - F.col("b_cnt"))
        .withColumn("tot_b", F.sum("b_cnt").over(w_all))
        .withColumn("tot_g", F.sum("g_cnt").over(w_all))
        .withColumn(
            "ks_point",
            F.when(
                (F.col("tot_b") > 0) & (F.col("tot_g") > 0),
                F.abs(
                    F.col("cum_b").cast(DoubleType()) / F.col("tot_b").cast(DoubleType())
                    - F.col("cum_g").cast(DoubleType()) / F.col("tot_g").cast(DoubleType())
                ),
            ).otherwise(F.lit(None).cast(DoubleType())),
        )
        .withColumn(
            "auc_contrib",
            F.col("g_cnt").cast(DoubleType())
            * (
                F.col("prev_cum_b").cast(DoubleType())
                + F.lit(0.5) * F.col("b_cnt").cast(DoubleType())
            ),
        )
    )

    df_metrics = df_curve.groupBy("obs_date").agg(
        F.round(F.max("ks_point"), 6).alias("ks"),
        F.when(
            (F.first("tot_b") > 0) & (F.first("tot_g") > 0),
            F.round(
                F.sum("auc_contrib")
                / (
                    F.first("tot_b").cast(DoubleType())
                    * F.first("tot_g").cast(DoubleType())
                ),
                6,
            ),
        )
        .otherwise(F.lit(None).cast(DoubleType()))
        .alias("auc"),
    )

    df_result = (
        df_stats.join(df_metrics, on="obs_date", how="left")
        .select(
            F.lit(model_name).cast(StringType()).alias("model_name"),
            F.lit(model_version).cast(StringType()).alias("model_version"),
            F.col("obs_date").cast(StringType()).alias("obs_date"),
            F.lit(etl_time).cast(StringType()).alias("etl_time"),
            F.col("ks").cast(DoubleType()).alias("ks"),
            F.col("auc").cast(DoubleType()).alias("auc"),
            F.col("total_cnt").cast(LongType()).alias("total_cnt"),
            F.col("good_cnt").cast(LongType()).alias("good_cnt"),
            F.col("bad_cnt").cast(LongType()).alias("bad_cnt"),
            F.col("grey_cnt").cast(LongType()).alias("grey_cnt"),
            F.col("bad_rate").cast(DoubleType()).alias("bad_rate"),
            F.col("avg_score").cast(DoubleType()).alias("avg_score"),
            F.lit(pt).cast(StringType()).alias("pt"),
        )
        .orderBy(F.col("obs_date").asc())
    )
    return df_result


def write_to_hive(spark, df_result, target_table, pt, logger):
    """Ensure target Hive table exists and overwrite partition pt='{pt}'."""
    create_sql = (
        f"CREATE TABLE IF NOT EXISTS {target_table} ("
        "model_name STRING COMMENT '模型名称', "
        "model_version STRING COMMENT '模型版本', "
        "obs_date STRING COMMENT '观察日期(季度, 格式YYYY-QN)', "
        "etl_time STRING COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)', "
        "ks DOUBLE COMMENT '季度KS指标(剔除灰客户)', "
        "auc DOUBLE COMMENT '季度AUC指标(剔除灰客户)', "
        "total_cnt BIGINT COMMENT '当季有效评分总样本数(好+灰+坏)', "
        "good_cnt BIGINT COMMENT '当季好客户样本数(y=0)', "
        "bad_cnt BIGINT COMMENT '当季坏客户样本数(y=1)', "
        "grey_cnt BIGINT COMMENT '当季灰客户样本数(y=0.5)', "
        "bad_rate DOUBLE COMMENT '当季好坏样本坏客户率', "
        "avg_score DOUBLE COMMENT '当季有效好坏样本平均模型分'"
        ") "
        "PARTITIONED BY (pt STRING COMMENT '数据分区日期') "
        "STORED AS PARQUET"
    )
    logger.info("Ensuring target Hive table exists: %s", target_table)
    spark.sql(create_sql)

    df_result.createOrReplaceTempView("v_ks_auc_result")
    insert_sql = (
        f"INSERT OVERWRITE TABLE {target_table} PARTITION (pt='{pt}') "
        "SELECT model_name, model_version, obs_date, etl_time, ks, auc, "
        "total_cnt, good_cnt, bad_cnt, grey_cnt, bad_rate, avg_score "
        "FROM v_ks_auc_result"
    )
    logger.info("Writing results to Hive table %s partition pt='%s'", target_table, pt)
    spark.sql(insert_sql)


def run_job(config, logger):
    """Run the production Hive Extract -> Compute -> Load pipeline."""
    etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(
        "Starting KS/AUC Hive job | pt=%s | model=%s(%s) | base_score=%.1f | pdo=%.1f",
        config["pt"],
        config["model_name"],
        config["model_version"],
        config["base_score"],
        config["pdo"],
    )

    spark = init_spark()
    try:
        df_raw = read_hive_source(
            spark=spark,
            source_table=config["source_table"],
            pt=config["pt"],
            logger=logger,
        )
        df_result = compute_quarterly_ks_auc(
            df_raw=df_raw,
            model_name=config["model_name"],
            model_version=config["model_version"],
            pt=config["pt"],
            base_score=config["base_score"],
            pdo=config["pdo"],
            etl_time=etl_time,
        )
        write_to_hive(
            spark=spark,
            df_result=df_result,
            target_table=config["target_table"],
            pt=config["pt"],
            logger=logger,
        )
        logger.info("Hive write completed for partition pt='%s'.", config["pt"])
    finally:
        spark.stop()
        logger.info("SparkSession stopped.")


def main():
    """CLI entrypoint."""
    logger = setup_logger()
    try:
        config = parse_cli_args(sys.argv[1:])
        run_job(config, logger)
    except Exception as exc:
        logger.error("Job failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
