import sys
import getopt
import logging
import base64
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    IntegerType,
    LongType,
    StringType,
    DoubleType,
    DateType,
    StructType,
    StructField,
)

# 相对上季度 PSI 任务的模型名称（与开发基底 PSI 区分）
MODEL_NAME_TEXT = '普惠实控人征信模型(相对PSI)'
EPS = 1e-6  # 平滑常数，避免分母为 0 或 ln(0)

# 目标表 ads_xw_model_psi 非分区字段的显式 Schema
OUTPUT_COLUMNS = [
    "model_name",
    "model_version",
    "obs_date",
    "bins",
    "base_line",
    "actual_line",
    "psi_bin",
    "etl_time",
    "actual_cnt",
]

OUTPUT_SCHEMA = StructType([
    StructField("model_name", StringType(), True),
    StructField("model_version", StringType(), True),
    StructField("obs_date", StringType(), True),
    StructField("bins", StringType(), True),
    StructField("base_line", DoubleType(), True),
    StructField("actual_line", DoubleType(), True),
    StructField("psi_bin", DoubleType(), True),
    StructField("etl_time", StringType(), True),
    StructField("actual_cnt", LongType(), True),
])


def log_step(step_name):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START: {step_name}")


def log_step_end(step_name, result_msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END:   {step_name}")
    print(f"  result: {result_msg}")
    print()


def parse_cli_args(argv):
    """解析命令行参数 -d <date> -t <tablename>，保持与 ads_xw_model_psi.py 一致。"""
    current_date = datetime.now().strftime("%Y%m%d")
    logging.basicConfig(format='[%(asctime)s] %(levelname)s: %(message)s', level=logging.INFO)
    try:
        opts, _ = getopt.getopt(argv, 'd:t:', ['help', '-d 20240606 -t tablename'])
    except getopt.GetoptError:
        logging.error("请输入至少2个参数：1.表名，2.批处理日期")
        logging.error(f"使用方法: python {sys.argv[0]} -d <date> -t <tablename>")
        sys.exit(10)

    params = dict(opts)
    dt = params.get('-d')
    tab_name = params.get('-t')
    if not dt or not tab_name:
        logging.error("请输入批处理日期和表名")
        sys.exit(11)

    ym = dt[:6]
    pt = (datetime.strptime(dt, "%Y%m%d") - timedelta(days=0)).strftime("%Y%m%d")
    logging.info(f"========== 监控模型为：[{MODEL_NAME_TEXT}] ==========")
    logging.info(f"========== 当日8位处理日期为：[{dt}] ==========")
    logging.info(f"========== 当日6位处理日期为：[{ym}] ==========")
    logging.info(f"========== 处理分区(pt)为：[{pt}] ==========")
    logging.info(f"========== 当前日期为：[{current_date}] ==========")
    logging.info(f"========== 加工的表名为：[{tab_name}] ==========")
    return dt, tab_name, ym, pt


# ============================================================
# 1. Init SparkSession
# ============================================================

def init_spark():
    """初始化支持 Hive 的 SparkSession。"""
    spark = (
        SparkSession.builder
        .appName("Relative_QoQ_PSI_Calculator")
        .enableHiveSupport()
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ============================================================
# 2. Read data from Hive
# ============================================================

def read_detail(detail_sql):
    """读取明细评分数据，并过滤掉 apply_date 或 score 为空的记录。"""
    spark = SparkSession.getActiveSession()
    df = spark.sql(detail_sql)
    df = df.select(
        F.col("proj_no").cast(StringType()).alias("proj_no"),
        F.col("pre_project_no").cast(StringType()).alias("pre_project_no"),
        F.col("cust_id").cast(StringType()).alias("cust_id"),
        F.col("cert_id").cast(StringType()).alias("cert_id"),
        F.col("score").cast(IntegerType()).alias("score"),
        F.col("apply_date").cast(DateType()).alias("apply_date"),
    ).filter(
        F.col("apply_date").isNotNull() & F.col("score").isNotNull()
    )
    return df


def read_baseline(baseline_sql):
    """
    读取分箱定义。
    注意：相对上季度 PSI 仅沿用 baseline 表的固定分箱区间 [bins, bin_min, bin_max] 和 model_version，
    不使用其开发阶段占比 rate，基底分布由上一季度实际数据计算得出。
    """
    spark = SparkSession.getActiveSession()
    df = spark.sql(baseline_sql)
    df = df.select(
        F.col("model_name").cast(StringType()).alias("model_name"),
        F.col("model_version").cast(StringType()).alias("model_version"),
        F.col("bins").cast(StringType()).alias("bins"),
        F.col("bin_min").cast(IntegerType()).alias("bin_min"),
        F.col("bin_max").cast(IntegerType()).alias("bin_max"),
        F.col("rate").cast(DoubleType()).alias("rate"),
    )
    return df


# ============================================================
# 3. Add quarter column
# ============================================================

def add_quarter(df_detail):
    """基于授信申请时间 apply_date 划分季度，格式为 'YYYY-QN'。"""
    return df_detail.withColumn(
        "quarter",
        F.concat(
            F.year(F.col("apply_date")).cast(StringType()),
            F.lit("-Q"),
            F.quarter(F.col("apply_date")).cast(StringType()),
        ),
    )


# ============================================================
# 4. Per-quarter binning & relative QoQ PSI calculation
# ============================================================

def assign_to_bins_by_quarter(df_detail, df_baseline):
    """
    按 baseline 固定区间 [bin_min, bin_max)（左闭右开）对每个季度分别统计分箱样本数与实际占比。
    通过季度 × 分箱的笛卡尔积补齐 0 样本分箱，确保相邻季度分箱结构完全对齐。
    """
    spark = SparkSession.getActiveSession()

    bins_data = (
        df_baseline.select("model_version", "bins", "bin_min", "bin_max")
        .orderBy("bin_min")
        .collect()
    )
    n_bins = len(bins_data)
    if n_bins == 0:
        return pd.DataFrame(
            columns=["model_version", "quarter", "bin_id", "bins", "actual_rate", "actual_cnt", "sample_cnt"]
        )

    model_version = str(bins_data[0]["model_version"])

    # 构造左闭右开分箱 CASE WHEN 表达式
    conditions = [
        f"WHEN (score >= {b['bin_min']} AND score < {b['bin_max']}) THEN {i}"
        for i, b in enumerate(bins_data)
    ]
    bin_expr = "CASE " + " ".join(conditions) + " ELSE -1 END"

    df_binned = df_detail.select(
        F.col("quarter"),
        F.expr(bin_expr).alias("bin_id"),
        F.lit(1).alias("cnt"),
    )

    # 每个季度总样本数作为占比分母
    df_q_total = df_binned.groupBy("quarter").agg(F.sum("cnt").alias("q_total"))
    # 每个季度每个分箱的实际样本数
    df_counts = df_binned.groupBy("quarter", "bin_id").agg(F.sum("cnt").alias("cnt"))

    # 季度 × 分箱笛卡尔积，补齐没有样本落入的分箱（cnt=0）
    quarters_df = df_binned.select("quarter").distinct()
    bin_ids_df = spark.createDataFrame(
        [(i, b["bins"]) for i, b in enumerate(bins_data)],
        schema=StructType([
            StructField("bin_id", IntegerType(), False),
            StructField("bins", StringType(), True),
        ]),
    )
    cross = quarters_df.crossJoin(bin_ids_df)

    df_joined = (
        cross.join(df_counts, on=["quarter", "bin_id"], how="left")
        .fillna({"cnt": 0})
        .join(df_q_total, on="quarter", how="left")
        .withColumn("actual_rate", F.col("cnt") / F.col("q_total"))
        .withColumn("actual_cnt", F.col("cnt"))
    )

    result = df_joined.select(
        F.lit(model_version).alias("model_version"),
        "quarter",
        "bin_id",
        "bins",
        "actual_rate",
        "actual_cnt",
        F.col("q_total").alias("sample_cnt"),
    ).orderBy("quarter", "bin_id")

    pdf = result.toPandas()
    pdf["bin_id"] = pdf["bin_id"].astype(int)
    pdf["actual_rate"] = pdf["actual_rate"].astype(float)
    pdf["actual_cnt"] = pdf["actual_cnt"].astype(int)
    pdf["sample_cnt"] = pdf["sample_cnt"].astype(int)
    return pdf


def _quarter_sort_key(quarter_str):
    """将 'YYYY-QN' 解析为 (年, 季度) 元组，确保按时间先后排序。"""
    year_part, q_part = str(quarter_str).split("-Q")
    return int(year_part), int(q_part)


def calculate_qoq_psi(pdf_quarter_binned, model_name=MODEL_NAME_TEXT, etl_time=None):
    """
    计算每个季度相对于上一个季度的 PSI：
      - 按时间顺序排列季度，普通季度以上一季度实际分箱占比作为 base_line；
      - 最早的季度无上一季度可对比，以自身实际占比作为 base_line（psi_bin = 0）；
      - 公式：psi_bin = (p - q) * ln(p / q)，其中 p、q 均以 EPS=1e-6 做平滑下限裁剪。
    """
    if pdf_quarter_binned is None or pdf_quarter_binned.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    if etl_time is None:
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    sorted_quarters = sorted(
        pdf_quarter_binned["quarter"].unique(),
        key=_quarter_sort_key,
    )

    # 构建 (quarter, bin_id) -> actual_rate 映射，便于按分箱对齐上一季度占比
    rate_lookup = {
        (row["quarter"], int(row["bin_id"])): float(row["actual_rate"])
        for _, row in pdf_quarter_binned.iterrows()
    }

    result_frames = []
    for idx, cur_q in enumerate(sorted_quarters):
        # 最早季度以自身作为基底，其余季度以上一个季度作为基底
        base_q = cur_q if idx == 0 else sorted_quarters[idx - 1]
        cur_df = pdf_quarter_binned[pdf_quarter_binned["quarter"] == cur_q].sort_values("bin_id").copy()

        base_rates = np.array(
            [rate_lookup.get((base_q, int(bid)), 0.0) for bid in cur_df["bin_id"].values],
            dtype=float,
        )
        actual_rates = cur_df["actual_rate"].values.astype(float)

        q_clip = np.clip(base_rates, EPS, None)
        p_clip = np.clip(actual_rates, EPS, None)
        psi_vals = (p_clip - q_clip) * np.log(p_clip / q_clip)

        n = len(cur_df)
        q_result = pd.DataFrame({
            "model_name": [model_name] * n,
            "model_version": cur_df["model_version"].astype(str).values,
            "obs_date": cur_df["quarter"].astype(str).values,
            "bins": cur_df["bins"].astype(str).values,
            "base_line": np.round(base_rates, 4),
            "actual_line": np.round(actual_rates, 4),
            "psi_bin": np.round(psi_vals, 6),
            "etl_time": [etl_time] * n,
            "actual_cnt": cur_df["actual_cnt"].astype(int).values,
        })
        result_frames.append(q_result)

    return pd.concat(result_frames, ignore_index=True)[OUTPUT_COLUMNS]


# ============================================================
# 5. Write to Hive (idempotent overwrite for target model_name only)
# ============================================================

def write_to_hive(pdf, tab_name, pt, model_name=MODEL_NAME_TEXT):
    """
    幂等写入 Hive 分区表 msyz_ads.{tab_name} 的指定分区 pt：
      1. 先将同分区 pt 下其他 model_name 的既有记录 eagerly 拉取到 Pandas，
         避免 Spark INSERT OVERWRITE 读写同一路径冲突；
      2. 合并当前 model_name 的新结果后整分区覆写，既不覆盖原 PSI 数据又支持任务重跑。
    """
    spark = SparkSession.getActiveSession()
    target_table = tab_name if "." in tab_name else f"msyz_ads.{tab_name}"

    existing_sql = f"""
        SELECT model_name, model_version, obs_date, bins, base_line,
               actual_line, psi_bin, etl_time, actual_cnt
        FROM {target_table}
        WHERE pt = {pt}
          AND (model_name IS NULL OR model_name != '{model_name}')
    """
    existing_pdf = spark.sql(existing_sql).toPandas()

    if existing_pdf.empty:
        merged_pdf = pdf[OUTPUT_COLUMNS].copy()
    else:
        merged_pdf = pd.concat(
            [existing_pdf[OUTPUT_COLUMNS], pdf[OUTPUT_COLUMNS]],
            ignore_index=True,
        )

    # 统一字段类型，防止空表/合并导致 Spark Schema 推断异常
    for col in ("model_name", "model_version", "obs_date", "bins", "etl_time"):
        merged_pdf[col] = merged_pdf[col].astype(str)
    for col in ("base_line", "actual_line", "psi_bin"):
        merged_pdf[col] = merged_pdf[col].astype(float)
    merged_pdf["actual_cnt"] = merged_pdf["actual_cnt"].astype(int)

    sdf = spark.createDataFrame(merged_pdf, schema=OUTPUT_SCHEMA)
    sdf.coalesce(1).createOrReplaceTempView("temp_sdf_qoq")

    hive_query = f"""
        INSERT OVERWRITE TABLE {target_table} PARTITION(pt = {pt})
        SELECT model_name
               ,model_version
               ,obs_date
               ,bins
               ,base_line
               ,actual_line
               ,psi_bin
               ,etl_time
               ,actual_cnt
        FROM temp_sdf_qoq
    """
    spark.sql(hive_query)


# ============================================================
# 6. Main pipeline
# ============================================================

def main(tab_name, pt, detail_sql, baseline_sql):
    """主流程：初始化 Spark -> 读取明细与分箱 -> 季度分箱 -> 相对上季度 PSI -> 幂等写入 Hive。"""
    step = "Step 1: init SparkSession"
    log_step(step)
    try:
        spark = init_spark()
        log_step_end(step, "SparkSession initialized")
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        sys.exit(12)

    df_detail = None
    df_quarter_psi = None
    try:
        step = "Step 2: read detail from Hive"
        log_step(step)
        df_detail = read_detail(detail_sql).cache()
        total_count = df_detail.count()
        log_step_end(step, f"{total_count} rows, columns: {df_detail.columns}")

        step = "Step 3: read bin boundaries from Hive baseline"
        log_step(step)
        df_baseline = read_baseline(baseline_sql)
        baseline_count = df_baseline.count()
        log_step_end(step, f"{baseline_count} bins, columns: {df_baseline.columns}")

        step = "Step 4: bin scores by quarter"
        log_step(step)
        df_detail_q = add_quarter(df_detail)
        pdf_quarter_binned = assign_to_bins_by_quarter(df_detail_q, df_baseline)
        log_step_end(step, f"{len(pdf_quarter_binned)} quarter-bin rows")

        step = "Step 5: compute quarter-over-quarter relative PSI"
        log_step(step)
        etl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df_quarter_psi = calculate_qoq_psi(
            pdf_quarter_binned,
            model_name=MODEL_NAME_TEXT,
            etl_time=etl_time,
        )
        log_step_end(
            step,
            f"{df_quarter_psi.shape[0]} rows x {df_quarter_psi.shape[1]} cols, "
            f"columns: {list(df_quarter_psi.columns)}",
        )

        step = "Step 6: write relative PSI result to Hive (idempotent)"
        log_step(step)
        write_to_hive(df_quarter_psi, tab_name, pt, model_name=MODEL_NAME_TEXT)
        log_step_end(
            step,
            f"written to {tab_name} (pt={pt}, model_name={MODEL_NAME_TEXT}), "
            f"{df_quarter_psi.shape[0]} rows",
        )
    except Exception as e:
        log_step_end(step, f"failed: {e}")
        raise
    finally:
        try:
            if df_detail is not None:
                df_detail.unpersist()
        except Exception as e:
            logging.warning(f"unpersist failed: {e}")
        step = "Step 7: stop SparkSession"
        log_step(step)
        try:
            spark.stop()
            log_step_end(step, "SparkSession stopped")
        except Exception as e:
            log_step_end(step, f"failed: {e}")

    return df_quarter_psi


if __name__ == "__main__":
    DT, TAB_NAME, YM, pt = parse_cli_args(sys.argv[1:])

    detail_sql = f"""
        select proj_no as proj_no
               ,pre_project_no as pre_project_no
               ,cust_id as cust_id
               ,cert_id as cert_id
               ,case when cast(controller_model_score as bigint) < 0 then null else controller_model_score end as score
               ,apply_date as apply_date
        from msyz_ads.ads_xw_actual_controller_model_monitor
        where pt = {pt}
          and apply_date is not null
          and controller_model_score is not null
    """

    baseline_sql = """
        select model_name as model_name
               ,model_version as model_version
               ,bins as bins
               ,bin_min as bin_min
               ,bin_max as bin_max
               ,rate as rate
        from msyz_ads.ads_xw_actual_controller_model_baseline
        where model_name = '普惠实控人征信模型(开发)'
          and model_version = 1
    """

    main(
        tab_name=TAB_NAME,
        pt=pt,
        detail_sql=detail_sql,
        baseline_sql=baseline_sql,
    )
