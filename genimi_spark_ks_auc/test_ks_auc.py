# -*- coding: utf-8 -*-
"""
Automated Test Suite for PySpark Quarterly KS & AUC Job
-------------------------------------------------------
Tests:
  1. Cross-validation against independent NumPy/Pandas rank-sum AUC & ECDF KS
     across all 8 quarters of the generated mock dataset (pt='20261214').
  2. Score direction validation under Base=600, PDO=-60 (lower score = higher risk).
  3. Grey sample (y=0.5) exclusion from KS/AUC while preserving monitoring counts.
  4. Exact tie handling (identical scores & analytical partial-tie case).
  5. Edge cases (single-class quarters, grey-only quarter, NULL/dirty rows,
     partition isolation across different pt values).
  6. CLI getopt & Base64 parameter parsing validation.

Allowed standard/open-source libraries ONLY:
pyspark, pandas, numpy, sys, getopt, logging, base64, datetime (+ local module).
"""

import base64
import getopt
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import spark_ks_auc_job as job


def setup_logger():
    """Configure test logger."""
    logger = logging.getLogger("test_ks_auc")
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


def reference_ks_auc_numpy(df_pdf, pt, base_score=600.0, pdo=-60.0):
    """
    Independent NumPy/Pandas reference implementation of quarterly KS & AUC
    using Mann-Whitney U average ranks for AUC and threshold-grouped ECDF for KS.
    """
    sub = df_pdf[df_pdf["pt"].astype(str) == str(pt)].copy()
    sub["apply_dt"] = pd.to_datetime(sub["apply_date"], errors="coerce")
    sub["y_val"] = pd.to_numeric(sub["y_controller_model"], errors="coerce")
    sub["score_val"] = pd.to_numeric(sub["model_controller_score"], errors="coerce")

    valid = sub[
        sub["apply_dt"].notna()
        & sub["score_val"].notna()
        & np.isfinite(sub["score_val"])
        & sub["y_val"].isin([0.0, 0.5, 1.0])
    ].copy()

    valid["obs_date"] = (
        valid["apply_dt"].dt.year.astype(str)
        + "-Q"
        + valid["apply_dt"].dt.quarter.astype(str)
    )

    records = []
    for obs_date in sorted(valid["obs_date"].unique()):
        q_df = valid[valid["obs_date"] == obs_date]
        total_cnt = int(len(q_df))
        good_cnt = int((q_df["y_val"] == 0.0).sum())
        bad_cnt = int((q_df["y_val"] == 1.0).sum())
        grey_cnt = int((q_df["y_val"] == 0.5).sum())

        binary_df = q_df[q_df["y_val"].isin([0.0, 1.0])].copy()
        if good_cnt + bad_cnt > 0:
            bad_rate = round(bad_cnt / (good_cnt + bad_cnt), 6)
            avg_score = round(float(binary_df["score_val"].mean()), 2)
        else:
            bad_rate = np.nan
            avg_score = np.nan

        if good_cnt == 0 or bad_cnt == 0:
            ks_val = np.nan
            auc_val = np.nan
        else:
            # Map score to bad log-odds; with pdo < 0, lower score => higher risk
            risk = (binary_df["score_val"].values - base_score) * np.log(2.0) / pdo
            y_bin = binary_df["y_val"].values

            # Independent Mann-Whitney U rank-sum formula for exact AUC with ties
            ranks = pd.Series(risk).rank(method="average").values
            rank_sum_bad = float(ranks[y_bin == 1.0].sum())
            auc_raw = (rank_sum_bad - bad_cnt * (bad_cnt + 1) / 2.0) / (
                bad_cnt * good_cnt
            )
            auc_val = round(float(auc_raw), 6)

            # Threshold-grouped empirical CDF KS
            tmp = pd.DataFrame({"risk": risk, "y": y_bin})
            grp = (
                tmp.groupby("risk", as_index=False)
                .agg(
                    b_cnt=("y", lambda s: int((s == 1.0).sum())),
                    g_cnt=("y", lambda s: int((s == 0.0).sum())),
                )
                .sort_values("risk", ascending=False)
            )
            cum_b_rate = np.cumsum(grp["b_cnt"].values) / float(bad_cnt)
            cum_g_rate = np.cumsum(grp["g_cnt"].values) / float(good_cnt)
            ks_val = round(float(np.max(np.abs(cum_b_rate - cum_g_rate))), 6)

        records.append(
            {
                "obs_date": obs_date,
                "ks": ks_val,
                "auc": auc_val,
                "total_cnt": total_cnt,
                "good_cnt": good_cnt,
                "bad_cnt": bad_cnt,
                "grey_cnt": grey_cnt,
                "bad_rate": bad_rate,
                "avg_score": avg_score,
            }
        )

    return pd.DataFrame(records)


def run_spark_on_csv(spark, csv_path, pt, base_score=600.0, pdo=-60.0):
    """Helper to execute the Spark job's read + compute functions on a CSV."""
    raw_df = (
        spark.read.option("header", "true")
        .schema(job.SOURCE_CSV_SCHEMA)
        .csv(csv_path)
    )
    raw_df.createOrReplaceTempView("v_test_source")
    filtered_df = spark.sql(
        "SELECT proj_no, pre_project_no, apply_date, "
        "y_controller_model, model_controller_score "
        f"FROM v_test_source WHERE pt = '{pt}'"
    )
    res_df = job.compute_quarterly_ks_auc(
        df_raw=filtered_df,
        model_name="xw_controller_model",
        model_version="v1.0",
        pt=pt,
        base_score=base_score,
        pdo=pdo,
        etl_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    return res_df.toPandas()


def test_mock_dataset_cross_validation(spark, mock_csv_path, logger):
    """Compare Spark output against independent NumPy reference on full mock data."""
    spark_pdf = run_spark_on_csv(spark, mock_csv_path, pt="20261214")
    raw_pdf = pd.read_csv(mock_csv_path)
    ref_pdf = reference_ks_auc_numpy(raw_pdf, pt="20261214")

    assert len(spark_pdf) == len(ref_pdf) == 8, (
        f"Expected 8 quarters, got spark={len(spark_pdf)}, ref={len(ref_pdf)}"
    )
    assert list(spark_pdf["obs_date"]) == list(ref_pdf["obs_date"])

    for col in ("total_cnt", "good_cnt", "bad_cnt", "grey_cnt"):
        assert (spark_pdf[col].astype(int).values == ref_pdf[col].astype(int).values).all(), (
            f"Count mismatch in column {col}"
        )

    max_ks_diff = float(np.max(np.abs(spark_pdf["ks"].values - ref_pdf["ks"].values)))
    max_auc_diff = float(np.max(np.abs(spark_pdf["auc"].values - ref_pdf["auc"].values)))
    max_br_diff = float(
        np.max(np.abs(spark_pdf["bad_rate"].values - ref_pdf["bad_rate"].values))
    )
    max_sc_diff = float(
        np.max(np.abs(spark_pdf["avg_score"].values - ref_pdf["avg_score"].values))
    )

    assert max_ks_diff < 1e-6, f"KS discrepancy too large: {max_ks_diff}"
    assert max_auc_diff < 1e-6, f"AUC discrepancy too large: {max_auc_diff}"
    assert max_br_diff < 1e-6, f"bad_rate discrepancy too large: {max_br_diff}"
    assert max_sc_diff < 1e-2, f"avg_score discrepancy too large: {max_sc_diff}"

    logger.info(
        "[PASS] test_mock_dataset_cross_validation | max_ks_diff=%.2e | max_auc_diff=%.2e",
        max_ks_diff,
        max_auc_diff,
    )


def test_score_direction_and_grey_exclusion(spark, temp_dir, logger):
    """Verify pdo=-60 directionality and grey sample (y=0.5) exclusion."""
    csv_path = f"{temp_dir}/test_direction_grey.csv"
    rows = [
        # 2025-Q1: Perfect separation (bad scores < good scores) => AUC=1.0, KS=1.0
        ("P1", "", "2025-01-10", 1.0, 420, "20261214"),
        ("P2", "", "2025-01-15", 1.0, 450, "20261214"),
        ("P3", "", "2025-02-10", 0.0, 680, "20261214"),
        ("P4", "", "2025-03-01", 0.0, 720, "20261214"),
        # Grey samples in 2025-Q1 should NOT affect KS/AUC
        ("P5", "", "2025-02-20", 0.5, 400, "20261214"),
        ("P6", "", "2025-02-25", 0.5, 750, "20261214"),
        # 2025-Q2: Inverted separation (bad scores > good scores) => AUC=0.0, KS=1.0
        ("P7", "", "2025-04-10", 1.0, 750, "20261214"),
        ("P8", "", "2025-05-10", 0.0, 450, "20261214"),
    ]
    pd.DataFrame(
        rows,
        columns=[
            "proj_no",
            "pre_project_no",
            "apply_date",
            "y_controller_model",
            "model_controller_score",
            "pt",
        ],
    ).to_csv(csv_path, index=False)

    res = run_spark_on_csv(spark, csv_path, pt="20261214")
    q1 = res[res["obs_date"] == "2025-Q1"].iloc[0]
    q2 = res[res["obs_date"] == "2025-Q2"].iloc[0]

    assert q1["ks"] == 1.0 and q1["auc"] == 1.0, f"Unexpected Q1 metrics: {q1.to_dict()}"
    assert q1["total_cnt"] == 6 and q1["good_cnt"] == 2 and q1["bad_cnt"] == 2 and q1["grey_cnt"] == 2
    assert q2["ks"] == 1.0 and q2["auc"] == 0.0, f"Unexpected Q2 metrics: {q2.to_dict()}"

    logger.info("[PASS] test_score_direction_and_grey_exclusion")


def test_exact_tie_handling(spark, temp_dir, logger):
    """Verify exact tie handling for identical scores and partial ties."""
    csv_path = f"{temp_dir}/test_ties.csv"
    rows = [
        # 2025-Q1: All identical scores => KS=0.0, AUC=0.5
        ("T1", "", "2025-01-05", 1.0, 600, "20261214"),
        ("T2", "", "2025-01-06", 1.0, 600, "20261214"),
        ("T3", "", "2025-01-07", 0.0, 600, "20261214"),
        ("T4", "", "2025-01-08", 0.0, 600, "20261214"),
        # 2025-Q2: Analytical partial tie case
        # Scores: Bad=[500, 600], Good=[600, 700]
        # Pairwise outcomes: (500 vs 600)=1, (500 vs 700)=1, (600 vs 600)=0.5, (600 vs 700)=1 => AUC = 3.5/4 = 0.875
        # Risk desc: score=500 (b=1,g=0 -> cum_b=0.5, cum_g=0, diff=0.5),
        #            score=600 (b=1,g=1 -> cum_b=1.0, cum_g=0.5, diff=0.5),
        #            score=700 (b=0,g=1 -> cum_b=1.0, cum_g=1.0, diff=0.0) => KS = 0.5
        ("T5", "", "2025-04-05", 1.0, 500, "20261214"),
        ("T6", "", "2025-04-06", 1.0, 600, "20261214"),
        ("T7", "", "2025-04-07", 0.0, 600, "20261214"),
        ("T8", "", "2025-04-08", 0.0, 700, "20261214"),
    ]
    pd.DataFrame(
        rows,
        columns=[
            "proj_no",
            "pre_project_no",
            "apply_date",
            "y_controller_model",
            "model_controller_score",
            "pt",
        ],
    ).to_csv(csv_path, index=False)

    res = run_spark_on_csv(spark, csv_path, pt="20261214")
    q1 = res[res["obs_date"] == "2025-Q1"].iloc[0]
    q2 = res[res["obs_date"] == "2025-Q2"].iloc[0]

    assert q1["ks"] == 0.0 and q1["auc"] == 0.5, f"Unexpected Q1 tie metrics: {q1.to_dict()}"
    assert q2["ks"] == 0.5 and q2["auc"] == 0.875, f"Unexpected Q2 tie metrics: {q2.to_dict()}"

    logger.info("[PASS] test_exact_tie_handling")


def test_edge_cases_and_partition_isolation(spark, temp_dir, logger):
    """Verify single-class quarters, dirty rows, and partition filtering."""
    csv_path = f"{temp_dir}/test_edges.csv"
    rows = [
        # 2025-Q1: Good only => ks/auc NULL
        ("E1", "", "2025-01-01", 0.0, 650, "20261214"),
        # 2025-Q2: Bad only => ks/auc NULL
        ("E2", "", "2025-04-01", 1.0, 480, "20261214"),
        # 2025-Q3: Grey only => ks/auc NULL, bad_rate NULL
        ("E3", "", "2025-07-01", 0.5, 580, "20261214"),
        # 2025-Q4: Valid pair + dirty rows that must be ignored
        ("E4", "", "20251001", 1.0, 500, "20261214"),
        ("E5", "", "2025-10-15 12:30:00", 0.0, 700, "20261214"),
        ("E_NULL_SCORE", "", "2025-10-20", 1.0, np.nan, "20261214"),
        ("E_NULL_Y", "", "2025-10-21", np.nan, 600, "20261214"),
        ("E_BAD_DATE", "", "not_a_date", 1.0, 500, "20261214"),
        ("E_BAD_Y", "", "2025-10-22", 2.0, 500, "20261214"),
        # Different partition pt='20261213' must be excluded
        ("E_OTHER_PT", "", "2025-10-25", 1.0, 790, "20261213"),
    ]
    pd.DataFrame(
        rows,
        columns=[
            "proj_no",
            "pre_project_no",
            "apply_date",
            "y_controller_model",
            "model_controller_score",
            "pt",
        ],
    ).to_csv(csv_path, index=False)

    res = run_spark_on_csv(spark, csv_path, pt="20261214")
    assert list(res["obs_date"]) == ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"]

    q1 = res[res["obs_date"] == "2025-Q1"].iloc[0]
    q2 = res[res["obs_date"] == "2025-Q2"].iloc[0]
    q3 = res[res["obs_date"] == "2025-Q3"].iloc[0]
    q4 = res[res["obs_date"] == "2025-Q4"].iloc[0]

    assert pd.isna(q1["ks"]) and pd.isna(q1["auc"])
    assert pd.isna(q2["ks"]) and pd.isna(q2["auc"])
    assert pd.isna(q3["ks"]) and pd.isna(q3["auc"]) and pd.isna(q3["bad_rate"])
    assert q4["total_cnt"] == 2 and q4["ks"] == 1.0 and q4["auc"] == 1.0

    logger.info("[PASS] test_edge_cases_and_partition_isolation")


def test_cli_getopt_and_b64_parsing(logger):
    """Verify getopt CLI parsing, Base64 decoding, and input validation."""
    payload = "pt=20261214\nmode=local\nmodel_name=b64_model\npdo=-60"
    b64_str = base64.b64encode(payload.encode("utf-8")).decode("utf-8")

    cfg = job.parse_cli_args(["--params_b64", b64_str, "--model_version", "v2.1"])
    assert cfg["pt"] == "20261214"
    assert cfg["mode"] == "local"
    assert cfg["model_name"] == "b64_model"
    assert cfg["model_version"] == "v2.1"
    assert cfg["pdo"] == -60.0

    # Invalid pt should raise ValueError
    raised = False
    try:
        job.parse_cli_args(["-p", "2026;DROP TABLE"])
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for unsafe pt parameter"

    # pdo == 0 should raise ValueError
    raised_pdo = False
    try:
        job.parse_cli_args(["-p", "20261214", "-d", "0"])
    except ValueError:
        raised_pdo = True
    assert raised_pdo, "Expected ValueError when pdo == 0"

    logger.info("[PASS] test_cli_getopt_and_b64_parsing")


def parse_args(argv):
    """Parse optional paths for test execution."""
    mock_csv_path = "genimi_spark_ks_auc/data/mock_ads_xw_strategy_summary_a_d.csv"
    temp_dir = "genimi_spark_ks_auc/output"
    opts, _ = getopt.getopt(argv, "i:t:", ["input=", "temp_dir="])
    for opt, val in opts:
        if opt in ("-i", "--input"):
            mock_csv_path = val.strip()
        elif opt in ("-t", "--temp_dir"):
            temp_dir = val.strip()
    return mock_csv_path, temp_dir


def main():
    logger = setup_logger()
    mock_csv_path, temp_dir = parse_args(sys.argv[1:])

    test_cli_getopt_and_b64_parsing(logger)

    spark = job.init_spark(mode="local", app_name="test_ads_xw_model_ks_auc")
    try:
        test_mock_dataset_cross_validation(spark, mock_csv_path, logger)
        test_score_direction_and_grey_exclusion(spark, temp_dir, logger)
        test_exact_tie_handling(spark, temp_dir, logger)
        test_edge_cases_and_partition_isolation(spark, temp_dir, logger)
    finally:
        spark.stop()

    logger.info("ALL TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
