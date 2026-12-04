"""
detector.py
-----------
Core Evidently AI drift analysis engine.

Compares reference (training) data against recent production inference logs
using ``evidently.presets.DataDriftPreset``, extracts structured drift metrics,
and generates an interactive HTML report.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from evidently import Report
from evidently.presets import DataDriftPreset
import pandas as pd

from app.core.config import settings


_COLUMN_PATTERN = re.compile(r"column=([^,\)]+)")
_THRESHOLD_PATTERN = re.compile(r"threshold=([0-9\.eE\-\+]+)")


@dataclass
class DriftReportResult:
    """Structured summary of an Evidently AI drift evaluation run."""

    timestamp: str
    reference_rows: int
    current_rows: int
    dataset_drift_detected: bool
    drifted_columns_count: int
    drifted_columns_share: float
    drift_share_threshold: float
    prediction_drift_score: Optional[float]
    report_path: str
    column_drift_scores: Dict[str, float] = field(default_factory=dict)
    mlflow_run_id: Optional[str] = None
    mlflow_status: str = "skipped"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _align_dataframes(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align column order and intersection between reference and current data."""
    common_cols: List[str] = [c for c in reference_df.columns if c in current_df.columns]
    if not common_cols:
        raise ValueError("No overlapping columns between reference and current datasets.")
    return reference_df[common_cols].copy(), current_df[common_cols].copy()


def _parse_evidently_metrics(
    snapshot_dict: Dict[str, Any],
    drift_share_threshold: float,
) -> tuple[int, float, bool, Optional[float], Dict[str, float]]:
    """Extract summary counts, dataset drift flag, and per-column scores from Evidently 0.7+ output."""
    drifted_count = 0
    drifted_share = 0.0
    prediction_drift_score: Optional[float] = None
    column_scores: Dict[str, float] = {}

    for metric in snapshot_dict.get("metrics", []):
        metric_name = str(metric.get("metric_name", ""))
        value = metric.get("value")

        if metric_name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_count = int(round(float(value.get("count", 0))))
            drifted_share = float(value.get("share", 0.0))

        elif metric_name.startswith("ValueDrift") and isinstance(value, (int, float)):
            col_match = _COLUMN_PATTERN.search(metric_name)
            if col_match:
                col_name = col_match.group(1).strip()
                score = float(value)
                column_scores[col_name] = round(score, 6)
                if col_name == "predicted_country":
                    prediction_drift_score = round(score, 6)

    dataset_drift = drifted_share >= drift_share_threshold
    return (
        drifted_count,
        round(drifted_share, 6),
        dataset_drift,
        prediction_drift_score,
        column_scores,
    )


def run_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    reports_dir: Optional[Path] = None,
    drift_share_threshold: float = 0.5,
) -> DriftReportResult:
    """
    Execute Evidently AI DataDriftPreset and save the HTML report.

    Saves both ``latest_drift_report.html`` and a UTC-timestamped archive file.
    """
    if current_df.empty:
        raise ValueError("Current dataset is empty; cannot compute drift.")

    ref_aligned, cur_aligned = _align_dataframes(reference_df, current_df)

    report = Report([DataDriftPreset(drift_share=drift_share_threshold)])
    snapshot = report.run(current_data=cur_aligned, reference_data=ref_aligned)

    out_dir = Path(reports_dir) if reports_dir else settings.DRIFT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    latest_path = out_dir / "latest_drift_report.html"
    archived_path = out_dir / f"drift_report_{stamp}.html"

    snapshot.save_html(str(latest_path))
    snapshot.save_html(str(archived_path))

    (
        drifted_count,
        drifted_share,
        dataset_drift,
        prediction_drift_score,
        column_scores,
    ) = _parse_evidently_metrics(snapshot.dict(), drift_share_threshold)

    return DriftReportResult(
        timestamp=now.isoformat(),
        reference_rows=len(ref_aligned),
        current_rows=len(cur_aligned),
        dataset_drift_detected=dataset_drift,
        drifted_columns_count=drifted_count,
        drifted_columns_share=drifted_share,
        drift_share_threshold=drift_share_threshold,
        prediction_drift_score=prediction_drift_score,
        report_path=str(latest_path),
        column_drift_scores=column_scores,
    )
