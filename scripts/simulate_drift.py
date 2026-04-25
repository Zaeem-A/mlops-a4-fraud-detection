"""
Time-Based Data Drift Simulation (Task 7).

Simulates realistic concept drift by splitting the IEEE CIS transaction
dataset on TransactionDT (temporal split), sending requests from both
the early and late distributions to the inference API, then computing
an Evidently drift report and pushing the drift score back to the API.

Usage:
    python simulate_drift.py \
        --data-path /tmp/train_transaction.csv \
        --api-url   http://localhost:8000 \
        --n-samples 200

Requirements:
    pip install evidently requests pandas
"""

import argparse
import json
import logging
import random
import time
from typing import Dict, Any

import pandas as pd
import requests
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s'
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_to_features(row: pd.Series) -> Dict[str, Any]:
    """Convert a DataFrame row to the dict expected by POST /predict."""
    return {col: (None if pd.isna(v) else v) for col, v in row.items()}


def send_requests(
    api_url: str,
    df: pd.DataFrame,
    n: int,
    label: str
) -> int:
    """Send n random prediction requests from df; return number of fraud flags."""
    fraud_count = 0
    sample = df.sample(n=min(n, len(df)), random_state=42)
    endpoint = f"{api_url}/predict"

    for i, (_, row) in enumerate(sample.iterrows()):
        features = _row_to_features(row)
        try:
            resp = requests.post(
                endpoint,
                json={"features": features},
                timeout=10
            )
            resp.raise_for_status()
            result = resp.json()
            if result.get("is_fraud"):
                fraud_count += 1
            if (i + 1) % 50 == 0:
                logger.info(f"[{label}] Sent {i + 1}/{n} requests")
        except Exception as e:
            logger.warning(f"[{label}] Request {i+1} failed: {e}")

    logger.info(f"[{label}] Done — {fraud_count}/{n} flagged as fraud")
    return fraud_count


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> float:
    """
    Run an Evidently DataDriftPreset report and return the share of
    drifted features (0.0 = no drift, 1.0 = all features drifted).
    """
    # Sample to keep computation fast
    ref_sample = reference.sample(n=min(2000, len(reference)), random_state=0)
    cur_sample = current.sample(n=min(2000, len(current)), random_state=0)

    # Keep only numeric columns present in both
    num_cols = [
        c for c in ref_sample.columns
        if c in cur_sample.columns and pd.api.types.is_numeric_dtype(ref_sample[c])
    ]
    ref_sample = ref_sample[num_cols].fillna(0)
    cur_sample = cur_sample[num_cols].fillna(0)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_sample, current_data=cur_sample)

    result = report.as_dict()
    drift_info = result['metrics'][0]['result']
    drift_score = drift_info.get('share_of_drifted_columns', 0.0)
    n_drifted   = drift_info.get('number_of_drifted_columns', 0)
    n_total     = drift_info.get('number_of_columns', len(num_cols))

    logger.info(
        f"Evidently report — drifted columns: {n_drifted}/{n_total} "
        f"(score={drift_score:.4f})"
    )
    return float(drift_score)


def push_drift_score(api_url: str, drift_score: float):
    """Update the API's drift gauge via the /update_drift endpoint."""
    try:
        resp = requests.post(
            f"{api_url}/update_drift",
            json={"drift_score": drift_score, "recall": -1.0, "fpr": -1.0},
            timeout=5
        )
        resp.raise_for_status()
        logger.info(f"Drift score {drift_score:.4f} pushed to API successfully.")
    except Exception as e:
        logger.warning(f"Failed to push drift score to API: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="IEEE CIS time-based drift simulator")
    parser.add_argument(
        "--data-path", required=True,
        help="Path to train_transaction.csv (or any IEEE CIS CSV)"
    )
    parser.add_argument(
        "--api-url", default="http://localhost:8000",
        help="Base URL of the fraud detection serving API"
    )
    parser.add_argument(
        "--n-samples", type=int, default=200,
        help="Number of requests to send from each temporal partition"
    )
    parser.add_argument(
        "--report-path", default="/tmp/drift_report.html",
        help="Where to save the Evidently HTML report"
    )
    args = parser.parse_args()

    logger.info(f"Loading dataset from {args.data_path}")
    df = pd.read_csv(args.data_path)

    if 'TransactionDT' not in df.columns:
        raise ValueError("Dataset must contain 'TransactionDT' column for temporal split.")

    # ── Temporal split ───────────────────────────────────────────────────────
    median_dt = df['TransactionDT'].median()
    early = df[df['TransactionDT'] <= median_dt].copy()
    late  = df[df['TransactionDT'] >  median_dt].copy()

    logger.info(
        f"Temporal split — early: {len(early)} rows "
        f"(DT ≤ {int(median_dt)}), late: {len(late)} rows"
    )

    # Remove label from features before sending (keep isFraud only for stats)
    feature_cols = [c for c in df.columns if c != 'isFraud']
    early_X = early[feature_cols]
    late_X  = late[feature_cols]

    # ── Phase 1: requests from early (stable) distribution ───────────────────
    logger.info("=== Phase 1: Sending requests from EARLY (reference) distribution ===")
    send_requests(args.api_url, early_X, n=args.n_samples, label="EARLY")
    time.sleep(1)

    # ── Phase 2: requests from late (drifted) distribution ───────────────────
    logger.info("=== Phase 2: Sending requests from LATE (drifted) distribution ===")
    send_requests(args.api_url, late_X, n=args.n_samples, label="LATE")

    # ── Drift report ─────────────────────────────────────────────────────────
    logger.info("=== Computing Evidently drift report ===")
    drift_score = compute_drift(reference=early_X, current=late_X)

    # Save full HTML report
    try:
        report = Report(metrics=[DataDriftPreset()])
        ref_s = early_X.sample(n=min(2000, len(early_X)), random_state=0).fillna(0)
        cur_s = late_X.sample(n=min(2000, len(late_X)),  random_state=0).fillna(0)
        num_cols = [
            c for c in ref_s.columns
            if pd.api.types.is_numeric_dtype(ref_s[c])
        ]
        report.run(reference_data=ref_s[num_cols], current_data=cur_s[num_cols])
        report.save_html(args.report_path)
        logger.info(f"Full Evidently HTML report saved to {args.report_path}")
    except Exception as e:
        logger.warning(f"Could not save HTML report: {e}")

    # ── Push drift score to API ───────────────────────────────────────────────
    push_drift_score(args.api_url, drift_score)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DRIFT SIMULATION SUMMARY")
    print("=" * 60)
    print(f"  Reference (early) rows : {len(early)}")
    print(f"  Current   (late)  rows : {len(late)}")
    print(f"  Evidently drift score  : {drift_score:.4f}")
    print(f"  Drift alert threshold  : 0.50")
    print(f"  Alert triggered        : {'YES ⚠️' if drift_score > 0.5 else 'NO ✓'}")
    print(f"  HTML report            : {args.report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
