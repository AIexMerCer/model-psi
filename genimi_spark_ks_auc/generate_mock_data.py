# -*- coding: utf-8 -*-
"""
Mock Data Generator for msyz_ads.ads_xw_strategy_summary_a_d
-------------------------------------------------------------
Generates realistic credit-risk sample records across 8 quarters (2025-Q1 to
2026-Q4) for partition pt='20261214', plus an older partition pt='20261213'
and a small set of malformed/NULL dirty rows to verify defensive filtering.

Allowed standard/open-source libraries ONLY:
sys, getopt, logging, datetime, numpy, pandas.
"""

import getopt
import logging
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd


def setup_logger():
    """Configure console logger."""
    logger = logging.getLogger("generate_mock_data")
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


def generate_quarter_records(
    rng,
    year,
    quarter,
    n_rows,
    pt,
    signal_scale,
    intercept,
    start_seq,
):
    """
    Generate one quarter of credit application records using Base=600, PDO=-60.

    Latent bad log-odds z ~ Normal(0, 1);
    score = round(600 + (-60 / ln(2)) * (z * signal_scale + noise))
    """
    q_start_month = (quarter - 1) * 3 + 1
    q_start = date(year, q_start_month, 1)
    if quarter < 4:
        q_next = date(year, q_start_month + 3, 1)
    else:
        q_next = date(year + 1, 1, 1)
    span_days = (q_next - q_start).days

    day_offsets = rng.integers(0, span_days, size=n_rows)
    sec_offsets = rng.integers(0, 86400, size=n_rows)
    apply_dates = []
    for d_off, s_off in zip(day_offsets, sec_offsets):
        cur_d = q_start + timedelta(days=int(d_off))
        hh = int(s_off // 3600)
        mm = int((s_off % 3600) // 60)
        ss = int(s_off % 60)
        apply_dates.append(f"{cur_d.strftime('%Y-%m-%d')} {hh:02d}:{mm:02d}:{ss:02d}")

    # Latent risk factor (higher z -> higher bad probability)
    z_true = rng.normal(loc=0.0, scale=1.0, size=n_rows)
    logits = intercept + signal_scale * z_true
    bad_prob = 1.0 / (1.0 + np.exp(-logits))

    u = rng.uniform(0.0, 1.0, size=n_rows)
    # Assign 0 (good), 0.5 (grey ~10% band around intermediate risk), 1 (bad)
    y_vals = np.where(u < bad_prob, 1.0, 0.0)
    grey_mask = (np.abs(z_true) < 0.35) & (rng.uniform(0.0, 1.0, size=n_rows) < 0.36)
    y_vals = np.where(grey_mask, 0.5, y_vals)

    # Scorecard formula: Base=600, PDO=-60 (lower score = higher bad odds)
    pdo = -60.0
    base_score = 600.0
    score_noise = rng.normal(loc=0.0, scale=0.65, size=n_rows)
    log_odds_pred = logits + score_noise
    raw_scores = base_score + (pdo / np.log(2.0)) * log_odds_pred
    scores = np.clip(np.round(raw_scores), 300, 900).astype(int)

    proj_nos = [f"PROJ{year}Q{quarter}_{start_seq + i:06d}" for i in range(n_rows)]
    pre_proj_nos = [
        f"PRE{year}Q{quarter}_{start_seq + i:06d}" if (i % 5 != 0) else ""
        for i in range(n_rows)
    ]

    return pd.DataFrame(
        {
            "proj_no": proj_nos,
            "pre_project_no": pre_proj_nos,
            "apply_date": apply_dates,
            "y_controller_model": y_vals,
            "model_controller_score": scores,
            "pt": [pt] * n_rows,
        }
    )


def build_mock_dataset(seed=20261214, rows_per_quarter=800):
    """Build multi-quarter, multi-partition mock dataset with dirty edge rows."""
    rng = np.random.default_rng(seed)
    frames = []
    seq = 1

    # 8 quarters for main partition pt='20261214' with mild realistic drift
    quarter_specs = [
        (2025, 1, 1.45, -2.55),
        (2025, 2, 1.40, -2.50),
        (2025, 3, 1.32, -2.42),
        (2025, 4, 1.28, -2.35),
        (2026, 1, 1.20, -2.28),
        (2026, 2, 1.15, -2.22),
        (2026, 3, 1.08, -2.15),
        (2026, 4, 1.02, -2.10),
    ]

    for year, quarter, sig, inter in quarter_specs:
        df_q = generate_quarter_records(
            rng=rng,
            year=year,
            quarter=quarter,
            n_rows=rows_per_quarter,
            pt="20261214",
            signal_scale=sig,
            intercept=inter,
            start_seq=seq,
        )
        frames.append(df_q)
        seq += rows_per_quarter

    # Older partition pt='20261213' to verify partition pruning (WHERE pt = '{pt}')
    df_old_pt = generate_quarter_records(
        rng=rng,
        year=2025,
        quarter=1,
        n_rows=400,
        pt="20261213",
        signal_scale=1.30,
        intercept=-2.40,
        start_seq=900001,
    )
    frames.append(df_old_pt)

    # Dirty rows in pt='20261214' to test defensive filtering
    dirty_df = pd.DataFrame(
        [
            ("DIRTY_001", "PRE_D001", "2025-02-10 10:00:00", 0.0, np.nan, "20261214"),
            ("DIRTY_002", "PRE_D002", "2025-05-15 11:00:00", np.nan, 610, "20261214"),
            ("DIRTY_003", "PRE_D003", "", 1.0, 520, "20261214"),
            ("DIRTY_004", "PRE_D004", "invalid-date", 0.0, 640, "20261214"),
            ("DIRTY_005", "PRE_D005", "2026-03-20", 9.0, 590, "20261214"),
        ],
        columns=[
            "proj_no",
            "pre_project_no",
            "apply_date",
            "y_controller_model",
            "model_controller_score",
            "pt",
        ],
    )
    frames.append(dirty_df)

    full_df = pd.concat(frames, ignore_index=True)
    return full_df


def parse_args(argv):
    """Parse CLI options with getopt."""
    output_path = "genimi_spark_ks_auc/data/mock_ads_xw_strategy_summary_a_d.csv"
    rows_per_quarter = 800
    opts, _ = getopt.getopt(argv, "o:r:", ["output=", "rows_per_quarter="])
    for opt, val in opts:
        if opt in ("-o", "--output"):
            output_path = val.strip()
        elif opt in ("-r", "--rows_per_quarter"):
            rows_per_quarter = int(val.strip())
    return output_path, rows_per_quarter


def main():
    logger = setup_logger()
    output_path, rows_per_quarter = parse_args(sys.argv[1:])
    df = build_mock_dataset(rows_per_quarter=rows_per_quarter)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(
        "Generated mock dataset at %s | total_rows=%d | partitions=%s",
        output_path,
        len(df),
        df["pt"].value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
