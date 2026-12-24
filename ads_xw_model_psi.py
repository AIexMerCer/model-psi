import sys
import getopt
import logging
import base64
from datetime import datetime, timedelta
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DecimalType, DoubleType, LongType, StringType

# ============================================================
# 模型与任务参数配置（切换模型或周期只需修改此处变量）
# ============================================================
MODEL_CODE = "xw_controller"                    # 模型唯一编码（Hive 二级分区键）
MODEL_NAME = "普惠实控人征信模型"                # 模型名称
MODEL_VERSION = "1"                             # 模型版本
OBS_GRANULARITY = "quarter"                     # 观察周期粒度：'quarter'(季度) 或 'month'(月度)
DEV_MODEL_NAME = f"{MODEL_NAME}(开发)"           # 开发基底 PSI 输出模型名
QOQ_MODEL_NAME = f"{MODEL_NAME}(相对PSI)"        # 相对上周期 PSI 输出模型名

# 源表与基准表配置
SOURCE_TABLE = "msyz_ads.ads_xw_actual_controller_model_monitor"
SCORE_EXPR = (
    "case when cast(controller_model_score as decimal(32, 10)) < 0 then null "
    "else cast(controller_model_score as decimal(32, 10)) end"
)
DATE_COL = "apply_date"
EXTRA_WHERE = "controller_model_score is not null"

BASELINE_TABLE = "msyz_ads.ads_xw_actual_controller_model_baseline"
BASELINE_WHERE = f"model_name = '{DEV_MODEL_NAME}' and model_version = {MODEL_VERSION}"

DECIMAL_PRECISION = 32
DECIMAL_SCALE = 10
DECIMAL_TYPE = DecimalType(DECIMAL_PRECISION, DECIMAL_SCALE)
EPS = 1e-6  # 平滑常数，避免分母为 0 或 ln(0)

# 目标表 msyz_ads.ads_xw_model_psi 非分区字段清单（二级分区键为 pt, model_code）
OUTPUT_COLUMNS = [
    "model_name",
    "model_version",
    "obs_granularity",
    "obs_date",
    "bins",
    "base_line",
    "actual_line",
    "psi_bin",
    "etl_time",
    "actual_cnt",
]

CREATE_TABLE_DDL_TEMPLATE = """
    CREATE TABLE IF NOT EXISTS {target_table} (
        model_name      STRING  COMMENT '模型名称(含开发基底/相对PSI标识)',
        model_version   STRING  COMMENT '模型版本',
        obs_granularity STRING  COMMENT '观察时间粒度(quarter/month)',
        obs_date        STRING  COMMENT '观察周期(YYYY-QN 或 YYYY-MM)',
        bins            STRING  COMMENT '分箱区间描述',
        base_line       DECIMAL(32,10) COMMENT '基准占比(开发基准或上一周期实际占比)',
        actual_line     DECIMAL(32,10) COMMENT '当前周期实际占比',
        psi_bin         DECIMAL(32,10) COMMENT '分箱PSI贡献值',
        etl_time        STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
        actual_cnt      BIGINT  COMMENT '当前周期该分箱实际样本数'
    )
    COMMENT '小微多模型PSI监控结果表(含开发基底PSI与环比相对PSI)'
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
        .appName("PSI_Calculator")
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
# 2. Build SQL & read data from Hive (DoubleType scores/bins)
# ============================================================

def build_psi_sqls(pt):
    """根据顶部配置变量构建明细与基准查询 SQL。"""
    extra_clause = f"AND ({EXTRA_WHERE})" if EXTRA_WHERE else ""
    detail_sql = f"""
        SELECT {SCORE_EXPR} AS score
               ,{DATE_COL} AS apply_date
        FROM {SOURCE_TABLE}
        WHERE pt = '{pt}'
          AND {DATE_COL} IS NOT NULL
          {extra_clause}
    """

    baseline_sql = f"""
        SELECT model_name
               ,model_version
               ,bins
               ,bin_min
               ,bin_max
               ,rate
        FROM {BASELINE_TABLE}
        WHERE {BASELINE_WHERE}
    """
    return detail_sql, baseline_sql


def read_detail(detail_sql):
    """
    读取明细评分数据：
      - 先用 DoubleType 排除 NULL 与浮点 NaN（Spark 的 isnan 不支持 DecimalType）；
      - 再统一转为 DECIMAL(32,10)，兼容整数分、小数分与违约概率(0~1)模型并避免浮点舍入误差。
    """
    spark = SparkSession.getActiveSession()
    score_double = F.col("score").cast(DoubleType())
    return (
        spark.sql(detail_sql)
        .withColumn("_score_double", score_double)
        .withColumn("apply_date", parse_multi_format_date("apply_date"))
        .filter(
            F.col("apply_date").isNotNull()
            # 同时使用 isNotNull() 与 ~F.isnan()：Spark 中 NaN 不等于 NULL，isNotNull() 无法过滤浮点 NaN
            & F.col("_score_double").isNotNull()
            & (~F.isnan(F.col("_score_double")))
        )
        .select(
            F.col("score").cast(DECIMAL_TYPE).alias("score"),
            F.col("apply_date"),
        )
        .filter(F.col("score").isNotNull())
    )


def read_baseline(baseline_sql):
    """
    读取分箱定义并将 bin_min / bin_max / rate 统一转为 DECIMAL(32,10)。
    使用纯 Spark Window 生成确定性 bin_id，无需 collect() 到 Driver。
    """
    spark = SparkSession.getActiveSession()
    w_bin = Window.orderBy(F.col("bin_min").asc(), F.col("bin_max").asc())
    return (
        spark.sql(baseline_sql)
        .select(
            F.col("model_name").cast(StringType()).alias("model_name"),
            F.col("model_version").cast(StringType()).alias("model_version"),
            F.col("bins").cast(StringType()).alias("bins"),
            F.col("bin_min").cast(DECIMAL_TYPE).alias("bin_min"),
            F.col("bin_max").cast(DECIMAL_TYPE).alias("bin_max"),
            F.col("rate").cast(DECIMAL_TYPE).alias("rate"),
        )
        .withColumn("bin_id", (F.row_number().over(w_bin) - F.lit(1)).cast("int"))
    )


# ============================================================
# 3. Pure Spark period binning & dual PSI calculation (no toPandas)
# ============================================================

def bin_by_period(df_detail, df_baseline, granularity=OBS_GRANULARITY):
    """
    纯 Spark Broadcast Join 分箱：
      - 按 [bin_min, bin_max)（左闭右开）将样本划入对应分箱；
      - 通过 (观察周期 × 分箱) 笛卡尔积补齐 0 样本分箱，保证相邻周期分箱结构对齐；
      - 输出结果同时供 Overall PSI、开发基底 PSI、相对环比 PSI 复用（零重复扫表）。
    """
    df_period = add_obs_period(df_detail, date_col="apply_date", granularity=granularity, out_col="obs_date")
    df_b = F.broadcast(df_baseline.select("bin_id", "bins", "bin_min", "bin_max", "rate"))

    df_period_total = df_period.groupBy("obs_date", "_obs_sort_key").agg(
        F.count(F.lit(1)).cast(LongType()).alias("period_total")
    )

    df_counts = (
        df_period.join(
            df_b,
            (F.col("score") >= F.col("bin_min")) & (F.col("score") < F.col("bin_max")),
            how="left",
        )
        .filter(F.col("bin_id").isNotNull())
        .groupBy("obs_date", "_obs_sort_key", "bin_id")
        .agg(F.count(F.lit(1)).cast(LongType()).alias("actual_cnt"))
    )

    df_periods = df_period_total.select("obs_date", "_obs_sort_key")
    df_cross = df_periods.crossJoin(F.broadcast(df_baseline.select("bin_id", "bins", "rate")))

    return (
        df_cross.join(df_counts, on=["obs_date", "_obs_sort_key", "bin_id"], how="left")
        .fillna({"actual_cnt": 0})
        .join(df_period_total, on=["obs_date", "_obs_sort_key"], how="left")
        .withColumn(
            "actual_rate",
            F.when(
                F.col("period_total") > 0,
                F.col("actual_cnt").cast(DoubleType()) / F.col("period_total").cast(DoubleType()),
            ).otherwise(F.lit(0.0)),
        )
    )


def compute_overall_psi_from_binned(df_period_binned):
    """直接基于已分箱的 df_period_binned 汇总计算总体 PSI，消除逐箱循环扫表。"""
    grand_total_row = (
        df_period_binned.select("obs_date", "period_total")
        .distinct()
        .agg(F.coalesce(F.sum("period_total"), F.lit(0)).cast(DoubleType()).alias("grand_total"))
        .first()
    )
    grand_total = float(grand_total_row["grand_total"]) if grand_total_row else 0.0
    if grand_total <= 0.0:
        return 0.0

    q_clip = F.greatest(F.col("rate").cast(DoubleType()), F.lit(EPS))
    p_clip = F.greatest(F.col("overall_actual_rate"), F.lit(EPS))

    res_row = (
        df_period_binned.groupBy("bin_id", "rate")
        .agg(F.sum("actual_cnt").cast(DoubleType()).alias("bin_total"))
        .withColumn("overall_actual_rate", F.col("bin_total") / F.lit(grand_total))
        .withColumn("psi_bin", (p_clip - q_clip) * F.log(p_clip / q_clip))
        .agg(F.coalesce(F.sum("psi_bin"), F.lit(0.0)).alias("overall_psi"))
        .first()
    )
    return float(res_row["overall_psi"]) if res_row else 0.0


def compute_dual_psi(
    df_period_binned,
    dev_model_name=DEV_MODEL_NAME,
    qoq_model_name=QOQ_MODEL_NAME,
    model_version=MODEL_VERSION,
    granularity=OBS_GRANULARITY,
    etl_time=None,
):
    """
    纯 Spark Window 一次性计算两种 PSI 并合并（零 toPandas / 零 Python Worker）：
      1. 开发基底 PSI：以 baseline.rate 为 base_line；
      2. 相对环比 PSI：通过 F.lag() 取上一观察周期的实际占比为 base_line；
         最早周期无前置周期，以自身实际占比为基底（psi_bin = 0.0）。
    """
    if etl_time is None:
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. 开发基底 PSI（中间对数与除法保持 DoubleType 避免 Decimal 截断/溢出，落表前统一按 10 位小数转 DECIMAL(32,10)）
    q_dev = F.greatest(F.col("rate").cast(DoubleType()), F.lit(EPS))
    p_cur = F.greatest(F.col("actual_rate"), F.lit(EPS))
    df_dev_psi = df_period_binned.select(
        F.lit(str(dev_model_name)).cast(StringType()).alias("model_name"),
        F.lit(str(model_version)).cast(StringType()).alias("model_version"),
        F.lit(granularity).cast(StringType()).alias("obs_granularity"),
        F.col("obs_date").cast(StringType()).alias("obs_date"),
        F.col("bins").cast(StringType()).alias("bins"),
        F.round(F.col("rate"), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("base_line"),
        F.round(F.col("actual_rate"), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("actual_line"),
        F.round((p_cur - q_dev) * F.log(p_cur / q_dev), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("psi_bin"),
        F.lit(etl_time).cast(StringType()).alias("etl_time"),
        F.col("actual_cnt").cast(LongType()).alias("actual_cnt"),
        F.col("_obs_sort_key"),
        F.col("bin_id"),
    )

    # 2. 相对上一周期 PSI（使用整型 _obs_sort_key 确保跨年顺序正确）
    w_prev = Window.partitionBy("bin_id").orderBy(F.col("_obs_sort_key").asc())
    prev_rate = F.coalesce(F.lag(F.col("actual_rate"), 1).over(w_prev), F.col("actual_rate"))
    df_qoq_base = df_period_binned.withColumn("_base_rate", prev_rate)

    q_qoq = F.greatest(F.col("_base_rate"), F.lit(EPS))
    p_qoq = F.greatest(F.col("actual_rate"), F.lit(EPS))
    df_qoq_psi = df_qoq_base.select(
        F.lit(str(qoq_model_name)).cast(StringType()).alias("model_name"),
        F.lit(str(model_version)).cast(StringType()).alias("model_version"),
        F.lit(granularity).cast(StringType()).alias("obs_granularity"),
        F.col("obs_date").cast(StringType()).alias("obs_date"),
        F.col("bins").cast(StringType()).alias("bins"),
        F.round(F.col("_base_rate"), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("base_line"),
        F.round(F.col("actual_rate"), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("actual_line"),
        F.round((p_qoq - q_qoq) * F.log(p_qoq / q_qoq), DECIMAL_SCALE).cast(DECIMAL_TYPE).alias("psi_bin"),
        F.lit(etl_time).cast(StringType()).alias("etl_time"),
        F.col("actual_cnt").cast(LongType()).alias("actual_cnt"),
        F.col("_obs_sort_key"),
        F.col("bin_id"),
    )

    return (
        df_dev_psi.unionByName(df_qoq_psi)
        .orderBy("model_name", "_obs_sort_key", "bin_id")
        .select(*OUTPUT_COLUMNS)
    )


# ============================================================
# 4. Write to Hive secondary partition (pt, model_code)
# ============================================================

def write_to_hive(df_all_psi, tab_name, pt, model_code=MODEL_CODE):
    """原子覆写二级分区 (pt, model_code)，支持多模型并发跑批互不覆盖。"""
    spark = SparkSession.getActiveSession()
    target_table = tab_name if "." in tab_name else f"msyz_ads.{tab_name}"
    db_name = target_table.split(".", 1)[0]

    spark.sql(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    spark.sql(CREATE_TABLE_DDL_TEMPLATE.format(target_table=target_table))

    # coalesce(1) 避免默认 shuffle 分区产生过多零碎 Parquet 文件
    df_all_psi.select(*OUTPUT_COLUMNS).coalesce(1).createOrReplaceTempView("temp_sdf_psi")
    cols_sql = ", ".join(OUTPUT_COLUMNS)
    hive_query = (
        f"INSERT OVERWRITE TABLE {target_table} "
        f"PARTITION (pt = '{pt}', model_code = '{model_code}') "
        f"SELECT {cols_sql} FROM temp_sdf_psi"
    )
    spark.sql(hive_query)


# ============================================================
# 5. Main pipeline
# ============================================================

def main(tab_name, pt, granularity=OBS_GRANULARITY, model_version=MODEL_VERSION):
    """主流程：读取明细与基准 -> 纯 Spark 周期分箱 -> 总体PSI + 双PSI计算 -> 二级分区原子写入。"""
    step = "Step 1: init SparkSession"
    log_step(step)
    try:
        spark = init_spark()
        log_step_end(step, "SparkSession initialized")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        sys.exit(12)

    df_detail = None
    df_baseline = None
    df_period_binned = None
    df_all_psi = None
    try:
        detail_sql, baseline_sql = build_psi_sqls(pt)

        step = "Step 2: read detail from Hive"
        log_step(step)
        df_detail = read_detail(detail_sql).cache()
        total_count = df_detail.count()
        log_step_end(step, f"{total_count} valid rows, columns: {df_detail.columns}")
        if total_count == 0:
            logging.warning(f"模型 [{MODEL_CODE}] 分区 pt={pt} 无有效评分数据，跳过本次写入。")
            return None

        step = "Step 3: read baseline from Hive"
        log_step(step)
        df_baseline = read_baseline(baseline_sql).cache()
        baseline_count = df_baseline.count()
        log_step_end(step, f"{baseline_count} bins, columns: {df_baseline.columns}")
        if baseline_count == 0:
            logging.warning(f"模型 [{MODEL_CODE}] 未查询到 baseline 分箱定义，跳过本次写入。")
            return None

        step = "Step 4: bin scores by period (pure Spark Broadcast Join)"
        log_step(step)
        df_period_binned = bin_by_period(df_detail, df_baseline, granularity=granularity).cache()
        binned_rows = df_period_binned.count()
        log_step_end(step, f"{binned_rows} period-bin rows")

        step = "Step 5: compute overall PSI & dual PSI (pure Spark Window)"
        log_step(step)
        overall_psi = compute_overall_psi_from_binned(df_period_binned)
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df_all_psi = compute_dual_psi(
            df_period_binned,
            dev_model_name=DEV_MODEL_NAME,
            qoq_model_name=QOQ_MODEL_NAME,
            model_version=model_version,
            granularity=granularity,
            etl_time=etl_time,
        ).cache()
        result_count = df_all_psi.count()
        df_all_psi.show(50, truncate=False)
        log_step_end(step, f"overall PSI = {overall_psi:.10f}, output rows = {result_count}")

        step = "Step 6: write both PSI results to Hive secondary partition"
        log_step(step)
        write_to_hive(df_all_psi, tab_name, pt, model_code=MODEL_CODE)
        log_step_end(step, f"written to {tab_name} (pt={pt}, model_code={MODEL_CODE}), {result_count} rows")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        raise
    finally:
        try:
            for cached_df in (df_all_psi, df_period_binned, df_baseline, df_detail):
                if cached_df is not None:
                    cached_df.unpersist()
        except Exception as e:
            logging.warning(f"unpersist failed: {e}")
        step = "Step 7: stop SparkSession"
        log_step(step)
        try:
            spark.stop()
            log_step_end(step, "SparkSession stopped")
        except Exception as e:
            log_step_end(step, f"failed: {e}")

    return df_all_psi


if __name__ == "__main__":
    _, TAB_NAME, _, pt, granularity, model_version = parse_cli_args(sys.argv[1:])
    main(tab_name=TAB_NAME, pt=pt, granularity=granularity, model_version=model_version)
