import sys
import getopt
import logging
import base64
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, DoubleType, LongType, DateType

# 计算实控人模型的实时分 KS-AUC
model_name_text = '普惠实控人征信模型'
MODEL_VERSION = '1'
BASE_SCORE = 600.0
PDO = -60.0

# 初始化日志
current_date = datetime.now().strftime("%Y%m%d")
logging.basicConfig(format='[%(asctime)s] %(levelname)s: %(message)s', level=logging.INFO)

# 读取命令行，获取参数
try:
    opts, args = getopt.getopt(sys.argv[1:], 'd:t:', ['help', '-d 20240606 -t tablename'])
except getopt.GetoptError as err:
    logging.error("请输入至少2个参数：1.表名，2.批处理日期")
    logging.error(f"使用方法: python {sys.argv[0]} -d <date> -t <tablename>")
    sys.exit(10)

# 定义参数
params = dict(opts)
# 当日8位日期
DT = params.get('-d')
# 当前加工表名
TAB_NAME = params.get('-t')

if not DT or not TAB_NAME:
    logging.error("请输入批处理日期和表名")
    sys.exit(11)

# 当日6位日期
YM = DT[:6]
# 昨日8位日期
pt = (datetime.strptime(DT, "%Y%m%d") - timedelta(days=0)).strftime("%Y%m%d")
logging.info(f"========== 监控模型为：[{model_name_text}] ==========")
logging.info(f"========== 当日8位处理日期为：[{DT}] ==========")
logging.info(f"========== 当日6位处理日期为：[{YM}] ==========")
logging.info(f"========== 昨天8位处理日期(pt)为：[{pt}] ==========")
logging.info(f"========== 当前日期为：[{current_date}] ==========")
logging.info(f"========== 加工的表名为：[{TAB_NAME}] ==========")

# 说明：此处计算的 model_controller_score 是实控人模型的实时分；如需计算离线分，需使用表里的 _points 得分字段相加
detail_sql = f"""
    select model_controller_score
           ,y_controller_model
           ,apply_date
    from msyz_ads.ads_xw_strategy_summary_a_d
    where pt = '{pt}'
      and apply_date is not null
      and model_controller_score is not null
      and y_controller_model is not null
"""


def log_step(step_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START: {step_name}")


def log_step_end(step_name, result_msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END:   {step_name}")
    print(f"  result: {result_msg}")
    print()


# ============================================================
# 1. Init SparkSession
# ============================================================

def init_spark():
    """Init SparkSession with Hive support."""
    spark = (
        SparkSession.builder
        .appName("KS_AUC_Calculator")
        .enableHiveSupport()
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ============================================================
# 2. Read data from Hive
# ============================================================

def read_detail(detail_sql):
    """
    Read detail via spark.sql().
    Expected fields: model_controller_score, y_controller_model, apply_date
    Returns Spark DataFrame.
    """
    spark = SparkSession.getActiveSession()
    df = spark.sql(detail_sql)
    apply_str = F.trim(F.col("apply_date").cast(StringType()))
    df = df.select(
        F.col("model_controller_score").cast(DoubleType()).alias("model_controller_score"),
        F.col("y_controller_model").cast(DoubleType()).alias("y_controller_model"),
        # 清洗并解析 apply_date：兼容 yyyy-MM-dd(含时间) 与 yyyyMMdd 两种格式，其余非法格式置空
        F.when(
            apply_str.rlike(r"^\d{4}-\d{2}-\d{2}"),
            F.to_date(F.substring(apply_str, 1, 10), "yyyy-MM-dd"),
        )
        .when(
            apply_str.rlike(r"^\d{8}$"),
            F.to_date(apply_str, "yyyyMMdd"),
        )
        .otherwise(F.lit(None).cast(DateType()))
        .alias("apply_date"),
    )
    return df


# ============================================================
# 3. Add quarter column
# ============================================================

def add_quarter(df_detail):
    """
    Add 'obs_date' column to df_detail, format 'YYYY-QN'.
    Based on apply_date.
    """
    df = df_detail.withColumn(
        "obs_date",
        F.concat(
            F.year(F.col("apply_date")).cast(StringType()),
            F.lit("-Q"),
            F.quarter(F.col("apply_date")).cast(StringType()),
        ),
    )
    return df


# ============================================================
# 4. Quarterly KS & AUC calculation
# ============================================================

def calculate_quarterly_ks_auc(df_detail, model_name, model_version, base_score=BASE_SCORE, pdo=PDO):
    """
    Compute quarterly KS, AUC, and sample monitoring metrics.
    Grey samples (y_controller_model == 0.5) are included in total_cnt/grey_cnt
    and excluded from KS/AUC/bad_rate/avg_score calculations.
    """
    if pdo == 0:
        raise ValueError("PDO must not be 0")

    etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ln2 = float(np.log(2.0))

    df_valid = df_detail.filter(
        F.col("apply_date").isNotNull()
        # 同时使用 isNotNull() 与 ~F.isnan()：Spark 中 NaN 不等于 NULL，isNotNull() 无法过滤浮点 NaN，
        # 需一并排除以避免 NaN 污染 avg() 均值计算并扭曲窗口排序结果
        & F.col("model_controller_score").isNotNull()
        & (~F.isnan(F.col("model_controller_score")))
        & F.col("y_controller_model").isin(0.0, 0.5, 1.0)
    )
    df_q = add_quarter(df_valid)

    df_stats = (
        df_q.groupBy("obs_date")
        .agg(
            F.count(F.lit(1)).cast(LongType()).alias("total_cnt"),
            F.sum(F.when(F.col("y_controller_model") == 0.0, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("good_cnt"),
            F.sum(F.when(F.col("y_controller_model") == 1.0, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("bad_cnt"),
            F.sum(F.when(F.col("y_controller_model") == 0.5, F.lit(1)).otherwise(F.lit(0)))
            .cast(LongType())
            .alias("grey_cnt"),
            F.avg(
                F.when(F.col("y_controller_model").isin(0.0, 1.0), F.col("model_controller_score"))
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

    # 剔除灰样本(y=0.5)，基于 Base=600, PDO=-60 计算坏样本对数几率 risk_score
    df_binary = df_q.filter(F.col("y_controller_model").isin(0.0, 1.0)).withColumn(
        "risk_score",
        (F.col("model_controller_score") - F.lit(float(base_score))) * F.lit(ln2) / F.lit(float(pdo)),
    )

    df_grouped = df_binary.groupBy("obs_date", "risk_score").agg(
        F.sum(F.when(F.col("y_controller_model") == 1.0, F.lit(1)).otherwise(F.lit(0)))
        .cast(LongType())
        .alias("b_cnt"),
        F.sum(F.when(F.col("y_controller_model") == 0.0, F.lit(1)).otherwise(F.lit(0)))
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
        df_grouped
        .withColumn("cum_b", F.sum("b_cnt").over(w_cum))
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
            * (F.col("prev_cum_b").cast(DoubleType()) + F.lit(0.5) * F.col("b_cnt").cast(DoubleType())),
        )
    )

    df_metrics = df_curve.groupBy("obs_date").agg(
        F.round(F.max("ks_point"), 6).alias("ks"),
        F.when(
            (F.first("tot_b") > 0) & (F.first("tot_g") > 0),
            F.round(
                F.sum("auc_contrib")
                / (F.first("tot_b").cast(DoubleType()) * F.first("tot_g").cast(DoubleType())),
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
        )
        .orderBy("obs_date")
    )
    return df_result


# ============================================================
# 5. Write to Hive (partitioned table)
# ============================================================

def write_to_hive(df_result, tab_name, pt):
    """
    Create Hive partitioned table if not exists and overwrite partition pt.
    """
    spark = SparkSession.getActiveSession()
    target_table = tab_name if "." in tab_name else f"msyz_ads.{tab_name}"
    db_name = target_table.split(".", 1)[0]

    spark.sql(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    create_sql = f"""
        CREATE TABLE IF NOT EXISTS {target_table} (
            model_name    STRING  COMMENT '模型名称',
            model_version STRING  COMMENT '模型版本',
            obs_date      STRING  COMMENT '观察日期(季度, 格式YYYY-QN)',
            etl_time      STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
            ks            DOUBLE  COMMENT '季度KS指标(剔除灰客户)',
            auc           DOUBLE  COMMENT '季度AUC指标(剔除灰客户)',
            total_cnt     BIGINT  COMMENT '当季有效评分总样本数(好+灰+坏)',
            good_cnt      BIGINT  COMMENT '当季好客户样本数(y=0)',
            bad_cnt       BIGINT  COMMENT '当季坏客户样本数(y=1)',
            grey_cnt      BIGINT  COMMENT '当季灰客户样本数(y=0.5)',
            bad_rate      DOUBLE  COMMENT '当季好坏样本坏客户率',
            avg_score     DOUBLE  COMMENT '当季有效好坏样本平均模型分'
        )
        COMMENT '小微模型季度KS与AUC监控指标结果表'
        PARTITIONED BY (pt STRING COMMENT '数据分区日期')
        STORED AS PARQUET
    """
    spark.sql(create_sql)

    df_result.coalesce(1).createOrReplaceTempView("temp_ks_auc")
    hive_query = f"""
        INSERT OVERWRITE TABLE {target_table} PARTITION (pt = '{pt}')
        SELECT model_name
               ,model_version
               ,obs_date
               ,etl_time
               ,ks
               ,auc
               ,total_cnt
               ,good_cnt
               ,bad_cnt
               ,grey_cnt
               ,bad_rate
               ,avg_score
        FROM temp_ks_auc
    """
    spark.sql(hive_query)


# ============================================================
# 6. Main pipeline
# ============================================================

def main(tab_name, pt, detail_sql):
    """Main entry point."""
    step = "Step 1: init SparkSession"
    log_step(step)
    try:
        spark = init_spark()
        log_step_end(step, "SparkSession initialized")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        sys.exit(12)

    df_detail = None
    df_result = None
    try:
        step = "Step 2: read detail from Hive"
        log_step(step)
        df_detail = read_detail(detail_sql).cache()
        total_count = df_detail.count()
        log_step_end(step, f"{total_count} rows, columns: {df_detail.columns}")

        step = "Step 3: compute quarterly KS and AUC"
        log_step(step)
        df_result = calculate_quarterly_ks_auc(
            df_detail,
            model_name=model_name_text,
            model_version=MODEL_VERSION,
            base_score=BASE_SCORE,
            pdo=PDO,
        ).cache()
        df_result.show(truncate=False)
        log_step_end(step, f"columns: {df_result.columns}")

        step = "Step 4: write KS/AUC result to Hive"
        log_step(step)
        write_to_hive(df_result, tab_name, pt)
        log_step_end(step, f"written to {tab_name} (pt={pt})")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        raise
    finally:
        try:
            if df_result is not None:
                df_result.unpersist()
            if df_detail is not None:
                df_detail.unpersist()
        except Exception as e:
            logging.warning(f"unpersist failed: {e}")
        step = "Step 5: stop SparkSession"
        log_step(step)
        try:
            spark.stop()
            log_step_end(step, "SparkSession stopped")
        except Exception as e:
            log_step_end(step, f"failed: {e}")

    return df_result


if __name__ == "__main__":
    main(
        tab_name=TAB_NAME,
        pt=pt,
        detail_sql=detail_sql,
    )
