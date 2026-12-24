import sys
import getopt
import logging
import base64
from datetime import datetime, timedelta
import numpy as np
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, LongType, StringType

# ============================================================
# 模型与任务参数配置（切换模型或周期只需修改此处变量）
# ============================================================
MODEL_CODE = "xw_controller"                    # 模型唯一编码（Hive 二级分区键）
MODEL_NAME = "普惠实控人征信模型"                # 模型名称（计算实控人模型的实时分 KS-AUC）
MODEL_VERSION = "1"                             # 模型版本
OBS_GRANULARITY = "quarter"                     # 观察周期粒度：'quarter'(季度) 或 'month'(月度)

# 源表配置：model_controller_score 是实控人模型的实时分；如需计算离线分，可改为表里的 _points 得分相加
SOURCE_TABLE = "msyz_ads.ads_xw_strategy_summary_a_d"
SCORE_EXPR = "model_controller_score"
LABEL_COL = "y_controller_model"
DATE_COL = "apply_date"
EXTRA_WHERE = "model_controller_score is not null and y_controller_model is not null"

# 评分卡参数（若为直接输出违约概率的模型，将 BASE_SCORE / PDO 设为 None，并设置 HIGHER_IS_WORSE = True/False）
BASE_SCORE = 600.0
PDO = -60.0
HIGHER_IS_WORSE = None

# 好/坏/灰标签定义（支持多值元组；灰样本不参与 KS/AUC 计算但保留计数）
GOOD_LABELS = (0.0,)
BAD_LABELS = (1.0,)
GREY_LABELS = (0.5,)

# 目标表 msyz_ads.ads_xw_model_ks_auc 非分区字段清单（二级分区键为 pt, model_code）
OUTPUT_COLUMNS = [
    "model_name",
    "model_version",
    "obs_granularity",
    "obs_date",
    "etl_time",
    "ks",
    "auc",
    "total_cnt",
    "good_cnt",
    "bad_cnt",
    "grey_cnt",
    "bad_rate",
    "avg_score",
]

CREATE_TABLE_DDL_TEMPLATE = """
    CREATE TABLE IF NOT EXISTS {target_table} (
        model_name      STRING  COMMENT '模型名称',
        model_version   STRING  COMMENT '模型版本',
        obs_granularity STRING  COMMENT '观察时间粒度(quarter/month)',
        obs_date        STRING  COMMENT '观察周期(YYYY-QN 或 YYYY-MM)',
        etl_time        STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
        ks              DOUBLE  COMMENT '周期KS指标(剔除灰客户)',
        auc             DOUBLE  COMMENT '周期AUC指标(剔除灰客户)',
        total_cnt       BIGINT  COMMENT '当期有效评分总样本数(好+灰+坏)',
        good_cnt        BIGINT  COMMENT '当期好客户样本数',
        bad_cnt         BIGINT  COMMENT '当期坏客户样本数',
        grey_cnt        BIGINT  COMMENT '当期灰客户样本数',
        bad_rate        DOUBLE  COMMENT '当期好坏样本坏客户率',
        avg_score       DOUBLE  COMMENT '当期有效好坏样本平均模型分'
    )
    COMMENT '小微多模型周期KS与AUC监控指标结果表'
    PARTITIONED BY (
        pt         STRING COMMENT '数据分区日期(yyyyMMdd)',
        model_code STRING COMMENT '模型唯一编码(二级分区键, 隔离多模型写入)'
    )
    STORED AS PARQUET
"""


# ============================================================
# 1. 日志、参数与通用工具函数
# ============================================================

def log_step(step_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START: {step_name}")


def log_step_end(step_name, result_msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END:   {step_name}")
    print(f"  result: {result_msg}")
    print()


def parse_cli_args(argv):
    """解析命令行参数 -d <date> -t <tablename>，支持可选 -g / -v 覆盖顶部变量。"""
    current_date = datetime.now().strftime("%Y%m%d")
    logging.basicConfig(format='[%(asctime)s] %(levelname)s: %(message)s', level=logging.INFO)
    try:
        opts, _ = getopt.getopt(argv, "hd:t:g:v:", ["help", "dt=", "table=", "granularity=", "version="])
    except getopt.GetoptError:
        logging.error("请输入至少2个参数：-d <date> -t <tablename>")
        logging.error(f"使用方法: python {sys.argv[0]} -d <date> -t <tablename> [-g quarter|month] [-v <version>]")
        sys.exit(10)

    dt = None
    tab_name = None
    granularity = OBS_GRANULARITY
    model_version = MODEL_VERSION

    for opt, val in opts:
        if opt in ("-h", "--help"):
            print(f"使用方法: python {sys.argv[0]} -d <date> -t <tablename> [-g quarter|month] [-v <version>]")
            sys.exit(0)
        elif opt in ("-d", "--dt"):
            dt = val.strip()
        elif opt in ("-t", "--table"):
            tab_name = val.strip()
        elif opt in ("-g", "--granularity"):
            granularity = val.strip().lower()
        elif opt in ("-v", "--version"):
            model_version = val.strip()

    if not dt or not tab_name:
        logging.error("请输入批处理日期(-d)和目标表名(-t)")
        sys.exit(11)
    if granularity not in ("quarter", "month"):
        raise ValueError(f"不支持的观察粒度: {granularity!r}，仅支持 'quarter' 或 'month'")

    ym = dt[:6]
    pt = (datetime.strptime(dt, "%Y%m%d") - timedelta(days=0)).strftime("%Y%m%d")
    logging.info(f"========== 监控模型编码(model_code)：[{MODEL_CODE}] ==========")
    logging.info(f"========== 监控模型名称(model_name)：[{MODEL_NAME}] ==========")
    logging.info(f"========== 模型版本(model_version)：[{model_version}] ==========")
    logging.info(f"========== 观察时间粒度(granularity)：[{granularity}] ==========")
    logging.info(f"========== 当日8位处理日期(DT)：[{dt}] ==========")
    logging.info(f"========== 当日6位处理日期(YM)：[{ym}] ==========")
    logging.info(f"========== 处理分区(pt)：[{pt}] ==========")
    logging.info(f"========== 当前日期：[{current_date}] ==========")
    logging.info(f"========== 加工表名：[{tab_name}] ==========")
    return dt, tab_name, ym, pt, granularity, model_version


def init_spark():
    """初始化支持 Hive 的 SparkSession。"""
    spark = (
        SparkSession.builder
        .appName("KS_AUC_Calculator")
        .enableHiveSupport()
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def parse_multi_format_date(col_name):
    """统一解析多格式日期字段：兼容 yyyy-MM-dd、yyyy/MM/dd 与 yyyyMMdd，非法格式置空。"""
    date_str = F.trim(F.col(col_name).cast(StringType()))
    return (
        F.when(
            date_str.rlike(r"^\d{4}-\d{2}-\d{2}"),
            F.to_date(F.substring(date_str, 1, 10), "yyyy-MM-dd"),
        )
        .when(
            date_str.rlike(r"^\d{4}/\d{2}/\d{2}"),
            F.to_date(F.substring(date_str, 1, 10), "yyyy/MM/dd"),
        )
        .when(
            date_str.rlike(r"^\d{8}$"),
            F.to_date(date_str, "yyyyMMdd"),
        )
        .otherwise(F.lit(None).cast(DateType()))
    )


def add_obs_period(df, date_col="apply_date", granularity=OBS_GRANULARITY, out_col="obs_date"):
    """按季度(YYYY-QN)或月度(YYYY-MM)派生观察周期及整型排序键 _obs_sort_key。"""
    if granularity not in ("quarter", "month"):
        raise ValueError(f"不支持的观察粒度: {granularity!r}，仅支持 'quarter' 或 'month'")

    yr = F.year(F.col(date_col))
    if granularity == "quarter":
        qtr = F.quarter(F.col(date_col))
        return (
            df.withColumn(out_col, F.concat(yr.cast(StringType()), F.lit("-Q"), qtr.cast(StringType())))
            .withColumn("_obs_sort_key", (yr * F.lit(100) + qtr).cast("int"))
        )

    mon = F.month(F.col(date_col))
    return (
        df.withColumn(out_col, F.concat(yr.cast(StringType()), F.lit("-"), F.lpad(mon.cast(StringType()), 2, "0")))
        .withColumn("_obs_sort_key", (yr * F.lit(100) + mon).cast("int"))
    )


# ============================================================
# 2. Build SQL & read data from Hive
# ============================================================

def build_ks_detail_sql(pt):
    """根据顶部配置变量构建 KS/AUC 明细查询 SQL。"""
    extra_clause = f"AND ({EXTRA_WHERE})" if EXTRA_WHERE else ""
    return f"""
        SELECT {SCORE_EXPR} AS model_score
               ,{LABEL_COL} AS label_y
               ,{DATE_COL} AS apply_date
        FROM {SOURCE_TABLE}
        WHERE pt = '{pt}'
          AND {DATE_COL} IS NOT NULL
          {extra_clause}
    """


def read_detail(detail_sql):
    """读取明细评分数据，统一转换为 DoubleType 并解析多格式 apply_date。"""
    spark = SparkSession.getActiveSession()
    return (
        spark.sql(detail_sql)
        .select(
            F.col("model_score").cast(DoubleType()).alias("model_score"),
            F.col("label_y").cast(DoubleType()).alias("label_y"),
            parse_multi_format_date("apply_date").alias("apply_date"),
        )
    )


# ============================================================
# 3. Period KS & AUC calculation (flexible labels & direction)
# ============================================================

def calculate_period_ks_auc(
    df_detail,
    model_name=MODEL_NAME,
    model_version=MODEL_VERSION,
    granularity=OBS_GRANULARITY,
    base_score=BASE_SCORE,
    pdo=PDO,
    higher_is_worse=HIGHER_IS_WORSE,
    good_labels=GOOD_LABELS,
    bad_labels=BAD_LABELS,
    grey_labels=GREY_LABELS,
    etl_time=None,
):
    """
    计算各观察周期（季度/月度）的 KS、AUC 及样本监控统计：
      - 支持自定义好/坏/灰标签元组（good_labels / bad_labels / grey_labels）；
      - 灰样本计入 total_cnt 与 grey_cnt，剔除出 KS / AUC / bad_rate / avg_score；
      - 同时兼容评分卡模型（base_score + pdo）与直接概率模型（pdo=None + higher_is_worse）。
    """
    if etl_time is None:
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    good_labels = tuple(float(v) for v in good_labels)
    bad_labels = tuple(float(v) for v in bad_labels)
    grey_labels = tuple(float(v) for v in grey_labels)
    all_valid_labels = good_labels + bad_labels + grey_labels
    binary_labels = good_labels + bad_labels

    if not good_labels or not bad_labels:
        raise ValueError("GOOD_LABELS 与 BAD_LABELS 均不能为空")

    if pdo is not None:
        if pdo == 0:
            raise ValueError("PDO 不能为 0")
        ln2 = float(np.log(2.0))
        risk_expr = (F.col("model_score") - F.lit(float(base_score))) * F.lit(ln2) / F.lit(float(pdo))
    else:
        if higher_is_worse is None:
            raise ValueError("PDO 为 None 时必须显式指定 HIGHER_IS_WORSE (True/False)")
        risk_expr = F.col("model_score") if higher_is_worse else -F.col("model_score")

    df_valid = df_detail.filter(
        F.col("apply_date").isNotNull()
        # 同时使用 isNotNull() 与 ~F.isnan()：Spark 中 NaN 不等于 NULL，isNotNull() 无法过滤浮点 NaN，
        # 需一并排除以避免 NaN 污染 avg() 均值计算并扭曲窗口排序结果
        & F.col("model_score").isNotNull()
        & (~F.isnan(F.col("model_score")))
        & F.col("label_y").isin(*all_valid_labels)
    )
    df_p = add_obs_period(df_valid, date_col="apply_date", granularity=granularity, out_col="obs_date")

    is_good = F.col("label_y").isin(*good_labels)
    is_bad = F.col("label_y").isin(*bad_labels)
    is_grey = F.col("label_y").isin(*grey_labels) if grey_labels else F.lit(False)
    is_binary = F.col("label_y").isin(*binary_labels)

    df_stats = (
        df_p.groupBy("obs_date", "_obs_sort_key")
        .agg(
            F.count(F.lit(1)).cast(LongType()).alias("total_cnt"),
            F.sum(F.when(is_good, F.lit(1)).otherwise(F.lit(0))).cast(LongType()).alias("good_cnt"),
            F.sum(F.when(is_bad, F.lit(1)).otherwise(F.lit(0))).cast(LongType()).alias("bad_cnt"),
            F.sum(F.when(is_grey, F.lit(1)).otherwise(F.lit(0))).cast(LongType()).alias("grey_cnt"),
            F.avg(F.when(is_binary, F.col("model_score"))).alias("_avg_score_raw"),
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

    df_binary = df_p.filter(is_binary).withColumn("risk_score", risk_expr)

    # 进入窗口前先按 (obs_date, risk_score) 预聚合，精确处理同分并列(Tie)并防止窗口倾斜
    df_grouped = df_binary.groupBy("obs_date", "risk_score").agg(
        F.sum(F.when(is_bad, F.lit(1)).otherwise(F.lit(0))).cast(LongType()).alias("b_cnt"),
        F.sum(F.when(is_good, F.lit(1)).otherwise(F.lit(0))).cast(LongType()).alias("g_cnt"),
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

    return (
        df_stats.join(df_metrics, on="obs_date", how="left")
        .orderBy("_obs_sort_key")
        .select(
            F.lit(str(model_name)).cast(StringType()).alias("model_name"),
            F.lit(str(model_version)).cast(StringType()).alias("model_version"),
            F.lit(granularity).cast(StringType()).alias("obs_granularity"),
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
    )


# ============================================================
# 4. Write to Hive secondary partition (pt, model_code)
# ============================================================

def write_to_hive(df_result, tab_name, pt, model_code=MODEL_CODE):
    """原子覆写二级分区 (pt, model_code)，支持多模型并发跑批互不覆盖。"""
    spark = SparkSession.getActiveSession()
    target_table = tab_name if "." in tab_name else f"msyz_ads.{tab_name}"
    db_name = target_table.split(".", 1)[0]

    spark.sql(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    spark.sql(CREATE_TABLE_DDL_TEMPLATE.format(target_table=target_table))

    # coalesce(1) 避免默认 shuffle 分区产生过多零碎 Parquet 文件
    df_result.select(*OUTPUT_COLUMNS).coalesce(1).createOrReplaceTempView("temp_ks_auc")
    cols_sql = ", ".join(OUTPUT_COLUMNS)
    hive_query = (
        f"INSERT OVERWRITE TABLE {target_table} "
        f"PARTITION (pt = '{pt}', model_code = '{model_code}') "
        f"SELECT {cols_sql} FROM temp_ks_auc"
    )
    spark.sql(hive_query)


# ============================================================
# 5. Main pipeline
# ============================================================

def main(tab_name, pt, granularity=OBS_GRANULARITY, model_version=MODEL_VERSION):
    """主流程：读取明细 -> 空数据防御 -> 周期 KS/AUC 计算 -> 二级分区原子写入。"""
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
        detail_sql = build_ks_detail_sql(pt)

        step = "Step 2: read detail from Hive"
        log_step(step)
        df_detail = read_detail(detail_sql).cache()
        total_count = df_detail.count()
        log_step_end(step, f"{total_count} rows, columns: {df_detail.columns}")
        if total_count == 0:
            logging.warning(f"模型 [{MODEL_CODE}] 分区 pt={pt} 无明细数据，跳过本次写入。")
            return None

        step = "Step 3: compute period KS and AUC"
        log_step(step)
        df_result = calculate_period_ks_auc(
            df_detail,
            model_name=MODEL_NAME,
            model_version=model_version,
            granularity=granularity,
        ).cache()
        result_count = df_result.count()
        if result_count == 0:
            logging.warning(f"模型 [{MODEL_CODE}] 分区 pt={pt} 清洗后无有效样本，跳过本次写入。")
            return None
        df_result.show(50, truncate=False)
        log_step_end(step, f"{result_count} period rows, columns: {df_result.columns}")

        step = "Step 4: write KS/AUC result to Hive secondary partition"
        log_step(step)
        write_to_hive(df_result, tab_name, pt, model_code=MODEL_CODE)
        log_step_end(step, f"written to {tab_name} (pt={pt}, model_code={MODEL_CODE}), {result_count} rows")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        raise
    finally:
        try:
            for cached_df in (df_result, df_detail):
                if cached_df is not None:
                    cached_df.unpersist()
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
    _, TAB_NAME, _, pt, granularity, model_version = parse_cli_args(sys.argv[1:])
    main(tab_name=TAB_NAME, pt=pt, granularity=granularity, model_version=model_version)
