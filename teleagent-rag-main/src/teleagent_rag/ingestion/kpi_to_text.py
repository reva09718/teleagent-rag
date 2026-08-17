"""KPI-to-text converter for SpotLight O-RAN dataset.

Reads SpotLight CSV files (radio KPIs, platform KPIs) and converts anomalous
KPI windows into natural language descriptions for semantic anomaly matching.

This bridges numerical O-RAN data with the LLM-based RAG pipeline — a novel
contribution that enables text-based anomaly detection on real RAN data.

SpotLight dataset: https://github.com/netsys-edinburgh/SpotLight
  Sun et al., "SpotLight: Accurate, explainable and efficient anomaly
  detection for Open RAN", MobiCom 2024.
"""

import os
import csv
import math
import datetime
from typing import List, Dict, Optional, Tuple


# KPI anomaly thresholds (derived from SpotLight schema + telecom domain
# knowledge).  A KPI is "anomalous" when it crosses these thresholds.
THRESHOLDS = {
    "mac_dl_harq_nack_rate": {"high": 0.10, "label": "HARQ NACK rate",
                              "unit": "", "normal": "< 5%"},
    "mac_ul_CRC_Loss_Rate": {"high": 0.10, "label": "UL CRC loss rate",
                             "unit": "", "normal": "< 5%"},
    "mac_sinr_update_min": {"low": 0.0, "label": "minimum SINR",
                            "unit": "dB", "normal": "> 5 dB"},
    "mac_sinr_update_mean": {"low": 5.0, "label": "average SINR",
                             "unit": "dB", "normal": "> 10 dB"},
    "l1_McsMin": {"low": 5, "label": "minimum MCS index",
                  "unit": "", "normal": "> 10"},
    "l1_avg_mcs": {"low": 7, "label": "average MCS index",
                   "unit": "", "normal": "> 12"},
    "l1_ULMcsMin": {"low": 5, "label": "minimum UL MCS index",
                    "unit": "", "normal": "> 10"},
    "l1_avg_UL_mcs": {"low": 7, "label": "average UL MCS index",
                      "unit": "", "normal": "> 12"},
    "l1_PrbMax": {"high": 270, "label": "max PRB utilization",
                  "unit": " PRBs", "normal": "< 250"},
    "mac_dl_harq_max_cons_loss": {"high": 10, "label": "max consecutive HARQ NACKs",
                                  "unit": "", "normal": "< 5"},
}


def parse_label_file(path: str) -> List[Tuple[float, float]]:
    """Parse SpotLight label file into (start_s, end_s) timestamp pairs.

    The label file contains nanosecond-precision epoch timestamps, one pair
    per line: start_ns,end_ns
    """
    windows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 2:
                start_ns = int(parts[0])
                end_ns = int(parts[1])
                windows.append((start_ns / 1e9, end_ns / 1e9))
    return windows


def parse_csv_timestamp(ts_str: str) -> float:
    """Parse a CSV timestamp string to epoch seconds.

    SpotLight CSV timestamps have nanosecond precision (9 decimal places).
    Python's datetime only supports microseconds (6), so we truncate.
    """
    if not ts_str:
        return 0.0
    ts_str = ts_str.strip()
    try:
        # Truncate nanoseconds to microseconds (max 6 decimal places).
        if "." in ts_str:
            date_part, frac = ts_str.split(".", 1)
            frac = frac[:6]  # keep only microseconds
            ts_str = date_part + "." + frac
        dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
        return dt.replace(tzinfo=datetime.timezone.utc).timestamp()
    except (ValueError, AttributeError):
        try:
            dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            return dt.replace(tzinfo=datetime.timezone.utc).timestamp()
        except (ValueError, AttributeError):
            return 0.0


def safe_float(val) -> Optional[float]:
    """Convert a CSV cell to float, returning None for empty/invalid."""
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def find_anomaly_rows(csv_path: str, windows: List[Tuple[float, float]]
                      ) -> List[Dict]:
    """Find CSV rows that fall within anomaly time windows.

    Returns a list of dicts with the row data and the window index.
    """
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            ts = parse_csv_timestamp(row.get("timestamp", ""))
            for wi, (ws, we) in enumerate(windows):
                if ws <= ts <= we:
                    row["_window"] = wi
                    row["_timestamp"] = ts
                    rows.append(row)
                    break
        return rows


def kpis_to_text(rows: List[Dict]) -> str:
    """Convert anomalous KPI rows into a natural language description.

    Aggregates KPI values across the anomaly window, detects which KPIs
    cross anomaly thresholds, and produces a text summary suitable for
    semantic matching against the alarm knowledge base.
    """
    if not rows:
        return ""

    # Aggregate KPI values across rows in the window.
    kpi_values = {}
    for col in THRESHOLDS:
        vals = [safe_float(r.get(col)) for r in rows]
        vals = [v for v in vals if v is not None]
        if vals:
            kpi_values[col] = {
                "min": min(vals),
                "max": max(vals),
                "mean": sum(vals) / len(vals),
            }

    # Detect anomalies.
    anomalies = []
    for col, stats in kpi_values.items():
        thr = THRESHOLDS[col]
        label = thr["label"]
        unit = thr.get("unit", "")

        if "high" in thr and stats["max"] > thr["high"]:
            anomalies.append(
                "{0}: {1:.1f}{2} (threshold: {3}{2})".format(
                    label, stats["max"], unit, thr["high"]))
        elif "low" in thr and stats["min"] < thr["low"]:
            anomalies.append(
                "{0}: {1:.1f}{2} (threshold: {3}{2})".format(
                    label, stats["min"], unit, thr["low"]))

    # Count outliers across packet flow columns.
    outlier_cols = [c for c in rows[0] if "outlier" in c.lower()
                    and c not in THRESHOLDS]
    total_outliers = 0
    for row in rows:
        for col in outlier_cols:
            v = safe_float(row.get(col))
            if v is not None and v > 0:
                total_outliers += int(v)

    if total_outliers > 0:
        anomalies.append(
            "packet flow outliers: {0} detected across traffic queues".format(
                total_outliers))

    if not anomalies:
        return ""

    # Build the natural language description.
    ts_first = rows[0].get("_timestamp", 0)
    ts_last = rows[-1].get("_timestamp", 0)
    n_rows = len(rows)

    parts = []
    parts.append(
        "O-RAN KPI anomaly detected over {0} samples.".format(n_rows))
    parts.append("Anomalous indicators: " + "; ".join(anomalies) + ".")
    parts.append(
        "Affected layers: " + _affected_layers(anomalies) + ".")

    return " ".join(parts)


def _affected_layers(anomalies: List[str]) -> str:
    """Determine which protocol layers are affected based on anomaly types."""
    layers = set()
    text = " ".join(anomalies).lower()
    if "harq" in text or "crc" in text:
        layers.add("MAC/PHY (HARQ retransmissions, CRC failures)")
    if "sinr" in text or "mcs" in text:
        layers.add("PHY (radio link quality degradation)")
    if "prb" in text:
        layers.add("MAC (resource allocation stress)")
    if "outlier" in text:
        layers.add("PDCP/RLC (packet flow anomalies)")
    return ", ".join(sorted(layers)) if layers else "unknown"


def convert_csv_to_alarm_text(csv_path: str, label_path: Optional[str] = None
                              ) -> List[Dict]:
    """Full pipeline: CSV -> anomaly windows -> text descriptions.

    Args:
        csv_path: Path to SpotLight radio.csv or platform.csv.
        label_path: Path to label file with anomaly timestamps.
            If None, looks for a 'label' file next to the CSV.

    Returns:
        List of dicts with keys: window, text, n_rows, timestamp.
    """
    if label_path is None:
        label_path = os.path.join(os.path.dirname(csv_path), "label")

    if not os.path.exists(label_path):
        # No label file — scan entire CSV and detect anomalies by threshold.
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            all_rows = list(reader)
        # Split into chunks of 10 rows for analysis.
        results = []
        for i in range(0, len(all_rows), 10):
            chunk = all_rows[i:i + 10]
            text = kpis_to_text(chunk)
            if text:
                results.append({
                    "window": i // 10,
                    "text": text,
                    "n_rows": len(chunk),
                    "timestamp": chunk[0].get("timestamp", ""),
                })
        return results

    windows = parse_label_file(label_path)
    rows = find_anomaly_rows(csv_path, windows)

    # Group rows by window.
    by_window = {}
    for row in rows:
        wi = row["_window"]
        if wi not in by_window:
            by_window[wi] = []
        by_window[wi].append(row)

    results = []
    for wi in sorted(by_window.keys()):
        window_rows = by_window[wi]
        text = kpis_to_text(window_rows)
        if text:
            results.append({
                "window": wi,
                "text": text,
                "n_rows": len(window_rows),
                "timestamp": window_rows[0].get("timestamp", ""),
            })

    return results


def platform_to_text(csv_path: str, label_path: Optional[str] = None
                     ) -> List[Dict]:
    """Convert platform KPI CSV to alarm text.

    Platform KPIs include thread runtime, CPU contention, and PTP stats.
    Detects CPU contention by looking for runtime spikes in PDCP/scheduler
    threads.
    """
    if label_path is None:
        label_path = os.path.join(os.path.dirname(csv_path), "label")

    # Key platform threads to monitor (from SpotLight schema).
    thread_cols = [
        "gnb_cu_pdcp_0_0_pdcp_worker_0_total_runtime",
        "gnb_du_layer2_TxCtrl_DU1_C0_total_runtime",
        "gnb_du_layer2_rlcWorkrDU1__total_runtime",
        "l1app_main_fh_rx_bbdev-21_total_runtime",
        "l1app_main_fh_main_poll-22_total_runtime",
    ]

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    # Find thread columns that actually exist.
    available = [c for c in thread_cols if c in all_rows[0]]

    # Calculate baseline (median of first 100 rows).
    baseline = {}
    for col in available:
        vals = [safe_float(r.get(col)) for r in all_rows[:100]]
        vals = sorted([v for v in vals if v is not None])
        if vals:
            baseline[col] = vals[len(vals) // 2]

    results = []
    for i in range(0, len(all_rows), 10):
        chunk = all_rows[i:i + 10]
        anomalies = []
        for col in available:
            vals = [safe_float(r.get(col)) for r in chunk]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            max_val = max(vals)
            base = baseline.get(col, 0)
            if base > 0 and max_val > base * 3:
                thread_name = col.replace("_total_runtime", "").replace("_", " ")
                anomalies.append(
                    "{0} runtime spike: {1:.0f}s (baseline: {2:.0f}s, {3}x increase)".format(
                        thread_name, max_val, base, int(max_val / base)))

        if anomalies:
            text = "O-RAN platform anomaly detected. " + "; ".join(anomalies) + "."
            results.append({
                "window": i // 10,
                "text": text,
                "n_rows": len(chunk),
                "timestamp": chunk[0].get("timestamp", ""),
            })

    return results
