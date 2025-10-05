#!/usr/bin/env python3
"""
prom_month_export.py

One-off ops script to export a month (or arbitrary date range) of Prometheus metrics
related to EcoFlow into CSV and Parquet, plus a monthly summary and manifest.

Features
- Pulls configured metrics from Prometheus HTTP API /api/v1/query_range
- Writes per-metric raw time series and hourly aggregates (CSV + Parquet)
- Computes monthly kWh totals and KPIs (self-consumption, grid share, avg SoC)
- Emits a manifest.json capturing inputs and outputs for reproducibility
- Optional --mock mode to generate realistic synthetic data without Prometheus

Example:
python3 prom_month_export.py \
  --prom-url http://localhost:9090 \
  --start 2025-08-01 \
  --end   2025-08-31 \
  --step 60s \
  --tz America/Denver
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dateutil import parser as dateparser
try:
    import tomllib  # Python 3.11+
except Exception:  # pragma: no cover
    tomllib = None  # type: ignore
from requests.auth import HTTPBasicAuth

try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except Exception:  # pragma: no cover - fallback only for very old Pythons
    from tzdata import ZoneInfo  # type: ignore


# ----------------------------- Config and Constants -----------------------------

DEFAULT_METRICS_MAP: Dict[str, str] = {
    # prom_metric_name: output_basename
    "pv_input_w": "ecoflow_pv_input_watts",
    "load_power_w": "ecoflow_load_power_watts",
    "grid_import_w": "ecoflow_grid_import_watts",
    "grid_export_w": "ecoflow_grid_export_watts",
    "battery_soc_pct": "ecoflow_battery_soc_percent",
}

# For metrics that represent percentages (avg is better than sum across series)
PERCENT_METRICS = {"battery_soc_pct"}


@dataclasses.dataclass
class MetricResult:
    name: str
    output_basename: str
    raw: pd.DataFrame  # columns: [timestamp (tz-aware), value]
    hourly: pd.DataFrame  # hourly mean aggregation


def parse_step_to_timedelta(step: str) -> timedelta:
    """Parse a Prometheus step string like '60s', '5m', '1h' into a timedelta."""
    step = step.strip().lower()
    if step.endswith("ms"):
        n = float(step[:-2])
        return timedelta(milliseconds=n)
    if step.endswith("s"):
        n = float(step[:-1])
        return timedelta(seconds=n)
    if step.endswith("m"):
        n = float(step[:-1])
        return timedelta(minutes=n)
    if step.endswith("h"):
        n = float(step[:-1])
        return timedelta(hours=n)
    if step.endswith("d"):
        n = float(step[:-1])
        return timedelta(days=n)
    raise ValueError(f"Unrecognized step format: {step}")


def ensure_out_dir(base_out_dir: str) -> str:
    os.makedirs(base_out_dir, exist_ok=True)
    return base_out_dir


def prom_query_range(
    prom_url: str,
    query: str,
    start: datetime,
    end: datetime,
    step: str,
    *,
    timeout: int = 60,
    verify: bool = True,
    headers: Optional[Dict[str, str]] = None,
    base_path: Optional[str] = None,
    auth: Optional[HTTPBasicAuth] = None,
) -> dict:
    """Call Prometheus HTTP API for a range query and return parsed JSON data."""
    bp = ""
    if base_path:
        b = base_path.strip()
        if b and b != "/":
            if not b.startswith("/"):
                b = "/" + b
            if b.endswith("/"):
                b = b[:-1]
            bp = b
    endpoint = prom_url.rstrip("/") + f"{bp}/api/v1/query_range"
    params = {
        "query": query,
        # Prometheus accepts rfc3339 or unix seconds; use ISO to preserve tz
        "start": start.isoformat(),
        "end": end.isoformat(),
        "step": step,
    }
    resp = requests.get(endpoint, params=params, timeout=timeout, verify=verify, headers=headers, auth=auth)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {data}")
    return data["data"]


def combine_prom_series(result_data: dict, metric_name: str, tz: ZoneInfo, reduction: str) -> pd.DataFrame:
    """
    Combine possibly multiple time series from Prometheus into a single series.
    reduction: 'sum' or 'mean'
    Returns DataFrame with columns ['timestamp', 'value'] and tz-aware timestamps.
    """
    series_list = result_data.get("result", [])
    if not series_list:
        # empty DF
        return pd.DataFrame({"timestamp": [], "value": []})

    # Convert each series to a DataFrame
    frames = []
    for s in series_list:
        # Each 'value' item is [ <unix_time_seconds>, <string value> ], same in 'values' for range
        # For query_range results, the key is 'values'
        vals = s.get("values") or []
        if not vals:
            continue
        ts = [datetime.fromtimestamp(float(t), tz=timezone.utc).astimezone(tz) for t, _ in vals]
        vs = [float(v) if v not in (None, "NaN", "nan") else np.nan for _, v in vals]
        frames.append(pd.DataFrame({"timestamp": ts, "value": vs}))

    if not frames:
        return pd.DataFrame({"timestamp": [], "value": []})

    # Outer-join on timestamps, then reduce across columns
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on="timestamp", how="outer", suffixes=("", "_r"))
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Identify value columns
    value_cols = [c for c in df.columns if c != "timestamp"]
    if reduction == "mean":
        df["value"] = df[value_cols].mean(axis=1, skipna=True)
    else:  # sum
        df["value"] = df[value_cols].sum(axis=1, skipna=True)
    df = df[["timestamp", "value"]]
    # Deduplicate timestamps
    df = df.drop_duplicates(subset=["timestamp"]) 
    return df


def hourly_aggregate_mean(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ts = pd.DatetimeIndex(df["timestamp"])  # tz-aware
    s = pd.Series(df["value"].values, index=ts)
    hourly = s.resample("1h").mean()
    return pd.DataFrame({"timestamp": hourly.index, "value": hourly.values})


def integrate_power_w_series_to_kwh(df: pd.DataFrame) -> float:
    """
    Numerical integration of a power (Watts) time series to energy (kWh).
    Assumes piecewise-constant (left Riemann sum) between samples.
    """
    if df.empty:
        return 0.0
    ts = pd.DatetimeIndex(df["timestamp"])  # tz-aware
    values = pd.Series(pd.to_numeric(df["value"], errors="coerce").fillna(0.0).values, index=ts)
    if len(values) == 1:
        # assume a single sample represents 1 step; arbitrarily treat as 60s
        duration_s = 60.0
        wh = float(values.iloc[0]) * duration_s / 3600.0
        return wh / 1000.0
    # compute dt to next sample
    dt = values.index.to_series().shift(-1) - values.index.to_series()
    dt_seconds = dt.dt.total_seconds().ffill().fillna(60.0)
    # Left Riemann sum: sum(v_i * dt_i)
    watt_seconds = (values * dt_seconds).sum()
    wh = watt_seconds / 3600.0
    kwh = wh / 1000.0
    return float(kwh)


def clamp_label_selector(metric: str, selector: Optional[str]) -> str:
    """Append a label selector to a bare metric. If metric already contains '{', return as-is.
    selector should look like '{foo="bar"}' or 'foo="bar"'."""
    if not selector:
        return metric
    if "{" in metric:
        return metric
    s = selector.strip()
    if not s:
        return metric
    if not s.startswith("{"):
        s = "{" + s
    if not s.endswith("}"):
        s = s + "}"
    return metric + s


def fetch_metric_df_chunked(
    *,
    prom_url: str,
    metric: str,
    start: datetime,
    end: datetime,
    step: str,
    tz: ZoneInfo,
    reduction: str,
    timeout: int,
    verify: bool,
    headers: Optional[Dict[str, str]],
    base_path: Optional[str],
    chunk_days: int,
    auth: Optional[HTTPBasicAuth],
) -> pd.DataFrame:
    """Fetch a metric with chunked query_range calls to avoid Prometheus sample limits."""
    step_td = parse_step_to_timedelta(step)
    max_span = timedelta(days=max(1, chunk_days))
    frames: List[pd.DataFrame] = []
    cur = start
    while cur <= end:
        chunk_end = min(end, cur + max_span)
        data = prom_query_range(
            prom_url,
            metric,
            cur,
            chunk_end,
            step,
            timeout=timeout,
            verify=verify,
            headers=headers,
            base_path=base_path,
            auth=auth,
        )
        df_part = combine_prom_series(data, metric, tz, reduction)
        frames.append(df_part)
        # Advance start to next tick after chunk_end to avoid duplicate last sample
        cur = chunk_end + step_td

    if not frames:
        return pd.DataFrame({"timestamp": [], "value": []})
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return df


def write_outputs_for_metric(base_out_dir: str, out_prefix: str, mr: MetricResult) -> Dict[str, str]:
    os.makedirs(base_out_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    raw_csv = os.path.join(base_out_dir, f"{out_prefix}_raw.csv")
    raw_parquet = os.path.join(base_out_dir, f"{out_prefix}_raw.parquet")
    hourly_csv = os.path.join(base_out_dir, f"{out_prefix}_hourly.csv")
    hourly_parquet = os.path.join(base_out_dir, f"{out_prefix}_hourly.parquet")

    mr.raw.to_csv(raw_csv, index=False)
    mr.raw.to_parquet(raw_parquet, index=False)
    mr.hourly.to_csv(hourly_csv, index=False)
    mr.hourly.to_parquet(hourly_parquet, index=False)

    paths.update({
        "raw_csv": raw_csv,
        "raw_parquet": raw_parquet,
        "hourly_csv": hourly_csv,
        "hourly_parquet": hourly_parquet,
    })
    return paths


def compute_monthly_summary(
    metrics: Dict[str, MetricResult],
    roles: Optional[Dict[str, Optional[str]]] = None,
) -> pd.DataFrame:
    """
    Build a one-row DataFrame of kWh totals and KPIs based on available metrics.
    Columns:
    - pv_kwh, load_kwh, grid_import_kwh, grid_export_kwh, self_consumption, grid_share, avg_soc_pct
    """
    def kwh_of_by_key(key: str, default_metric: str) -> float:
        # Resolve preferred metric name from roles map, else fallback
        metric_name = None
        if roles and roles.get(key):
            metric_name = roles.get(key)
        else:
            metric_name = default_metric
        if not metric_name or metric_name not in metrics:
            return 0.0
        return integrate_power_w_series_to_kwh(metrics[metric_name].raw)

    pv_kwh = kwh_of_by_key("pv", "pv_input_w")
    load_kwh = kwh_of_by_key("load", "load_power_w")
    grid_import_kwh = kwh_of_by_key("grid_import", "grid_import_w")
    grid_export_kwh = kwh_of_by_key("grid_export", "grid_export_w")

    # KPIs
    self_consumption = None
    if pv_kwh > 0:
        self_consumption = 1.0 - (grid_export_kwh / pv_kwh)
    grid_share = None
    if load_kwh > 0:
        grid_share = grid_import_kwh / load_kwh

    avg_soc_pct = None
    soc_metric_name = None
    if roles and roles.get("soc"):
        soc_metric_name = roles.get("soc")
    else:
        soc_metric_name = "battery_soc_pct"
    if soc_metric_name in metrics and not metrics[soc_metric_name].raw.empty:
        avg_soc_pct = float(pd.to_numeric(metrics[soc_metric_name].raw["value"], errors="coerce").mean())

    data = {
        "pv_kwh": pv_kwh,
        "load_kwh": load_kwh,
        "grid_import_kwh": grid_import_kwh,
        "grid_export_kwh": grid_export_kwh,
        "self_consumption": self_consumption,
        "grid_share": grid_share,
        "avg_soc_pct": avg_soc_pct,
    }
    return pd.DataFrame([data])


def make_manifest(
    prom_url: str,
    start: datetime,
    end: datetime,
    step: str,
    tz_name: str,
    metrics_map: Dict[str, str],
    outputs: Dict[str, Dict[str, str]],
    roles: Optional[Dict[str, Optional[str]]] = None,
) -> dict:
    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "prom_url": prom_url,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "step": step,
        "timezone": tz_name,
        "metrics": metrics_map,
        "roles": roles or {},
        "artifacts": outputs,
        "version": 1,
    }


def make_manifest_env(
    prom_url: str,
    start: datetime,
    end: datetime,
    step: str,
    tz_name: str,
    metrics_map: Dict[str, str],
    outputs: Dict[str, Dict[str, str]],
    roles: Optional[Dict[str, Optional[str]]],
    environment: Optional[str],
) -> dict:
    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "prom_url": prom_url,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "step": step,
        "timezone": tz_name,
        "metrics": metrics_map,
        "roles": roles or {},
        "environment": environment,
        "artifacts": outputs,
        "version": 1,
    }


def synth_series(start: datetime, end: datetime, step: timedelta, tz: ZoneInfo) -> pd.DatetimeIndex:
    times = []
    t = start
    while t <= end:
        times.append(t)
        t = t + step
    return pd.DatetimeIndex(times)


def generate_mock_data(
    start: datetime,
    end: datetime,
    step: timedelta,
    tz: ZoneInfo,
) -> Dict[str, pd.DataFrame]:
    """Generate synthetic realistic-ish data for testing without Prometheus."""
    idx = synth_series(start, end, step, tz)
    hours = np.array([(ts.hour + ts.minute / 60.0) for ts in idx])

    # PV: bell-shaped curve in daylight with some noise
    pv = np.clip(2000 * np.sin((hours - 6) * math.pi / 12.0), 0, None)
    pv *= (0.9 + 0.2 * np.random.rand(len(idx)))

    # Load: base load + evening peak
    base = 300 + 50 * np.random.rand(len(idx))
    evening_peak = 1500 * np.exp(-((hours - 19) ** 2) / (2 * 1.5 ** 2))
    load = base + evening_peak

    # Grid import/export from difference (no battery model, simplistic)
    net = load - pv
    grid_import = np.clip(net, 0, None)
    grid_export = np.clip(-net, 0, None)

    # Battery SoC oscillates mildly
    soc = 50 + 20 * np.sin((hours) * math.pi / 12.0) + 5 * np.random.randn(len(idx))
    soc = np.clip(soc, 10, 95)

    def df(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"timestamp": idx, "value": values.astype(float)})

    return {
        "pv_input_w": df(pv),
        "load_power_w": df(load),
        "grid_import_w": df(grid_import),
        "grid_export_w": df(grid_export),
        "battery_soc_pct": df(soc),
    }


def run_export(
    prom_url: Optional[str],
    start: datetime,
    end: datetime,
    step: str,
    tz: ZoneInfo,
    out_dir: str,
    metrics_map: Dict[str, str],
    use_mock: bool = False,
    verify_tls: bool = True,
    bearer_token: Optional[str] = None,
    host_header: Optional[str] = None,
    label_selector: Optional[str] = None,
    base_path: Optional[str] = None,
    timeout: int = 60,
    chunk_days: int = 7,
    roles: Optional[Dict[str, Optional[str]]] = None,
    percent_metrics_extra: Optional[List[str]] = None,
    environment: Optional[str] = None,
    basic_user: Optional[str] = None,
    basic_pass: Optional[str] = None,
) -> Tuple[Dict[str, MetricResult], Dict[str, Dict[str, str]], str]:
    step_td = parse_step_to_timedelta(step)

    # Prepare base directory like out/2025-08 or out/YYYY-MM-DD_to_YYYY-MM-DD if range is not exact month
    if start.day == 1 and (end + timedelta(days=1)).day == 1 and start.month == end.month and start.year == end.year:
        base_name = f"{start.year:04d}-{start.month:02d}"
    else:
        base_name = f"{start.date().isoformat()}_to_{end.date().isoformat()}"
    base_out_dir = os.path.join(out_dir, base_name)
    os.makedirs(base_out_dir, exist_ok=True)

    metrics: Dict[str, MetricResult] = {}
    artifacts: Dict[str, Dict[str, str]] = {}

    if use_mock:
        mock = generate_mock_data(start, end, step_td, tz)

    headers: Optional[Dict[str, str]] = None
    if bearer_token or host_header:
        headers = {}
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"
        if host_header:
            headers["Host"] = host_header

    auth_obj: Optional[HTTPBasicAuth] = None
    if basic_user and basic_pass:
        auth_obj = HTTPBasicAuth(basic_user, basic_pass)

    percent_set = set(PERCENT_METRICS)
    if percent_metrics_extra:
        percent_set.update(m.strip() for m in percent_metrics_extra if m and m.strip())

    for metric_name, out_basename in metrics_map.items():
        if use_mock:
            df_raw = mock[metric_name].copy()
        else:
            # Determine reduction rule
            reduction = "mean" if metric_name in percent_set else "sum"
            prom_query = clamp_label_selector(metric_name, label_selector)
            df_raw = fetch_metric_df_chunked(
                prom_url=prom_url,  # type: ignore[arg-type]
                metric=prom_query,
                start=start,
                end=end,
                step=step,
                tz=tz,
                reduction=reduction,
                timeout=timeout,
                verify=verify_tls,
                headers=headers,
                base_path=base_path,
                chunk_days=chunk_days,
                auth=auth_obj,
            )

        # Hourly aggregate as mean
        df_hourly = hourly_aggregate_mean(df_raw)

        mr = MetricResult(name=metric_name, output_basename=out_basename, raw=df_raw, hourly=df_hourly)
        metrics[metric_name] = mr

        # Subdir per metric for cleanliness
        metric_dir = os.path.join(base_out_dir, out_basename)
        os.makedirs(metric_dir, exist_ok=True)
        paths = write_outputs_for_metric(metric_dir, out_basename, mr)
        artifacts[metric_name] = paths

    # Monthly summary CSV at base_out_dir
    summary_df = compute_monthly_summary(metrics, roles=roles)
    summary_csv_path = os.path.join(base_out_dir, "monthly_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    # Manifest
    manifest = make_manifest_env(
        prom_url or "mock://generator",
        start,
        end,
        step,
        tz.key if hasattr(tz, "key") else str(tz),
        metrics_map,
        {k: {**v} for k, v in artifacts.items()},
        roles=roles,
        environment=environment,
    )
    manifest_path = os.path.join(base_out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Also include summary in artifacts
    artifacts["monthly_summary"] = {"csv": summary_csv_path}
    artifacts["manifest"] = {"json": manifest_path}

    return metrics, artifacts, base_out_dir


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Prometheus EcoFlow metrics for a date range to CSV/Parquet")
    p.add_argument("--prom-url", type=str, help="Base URL of Prometheus, e.g., http://localhost:9090")
    p.add_argument("--start", required=True, help="Start date (inclusive), e.g., 2025-08-01 or full RFC3339 timestamp")
    p.add_argument("--end", required=True, help="End date (inclusive), e.g., 2025-08-31 or full RFC3339 timestamp")
    p.add_argument("--step", default="60s", help="Prometheus step resolution, e.g., 60s, 5m, 1h")
    p.add_argument("--tz", default="UTC", help="IANA timezone name, e.g., America/Denver")
    p.add_argument("--out-dir", default="out", help="Output directory root")
    # Config
    p.add_argument("--env", choices=["dev", "prod"], default=None, help="Environment to load config for (config/prom_export.<env>.toml)")
    p.add_argument("--config", type=str, default=None, help="Explicit TOML config file path")
    p.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS_MAP.keys()),
        help="Comma-separated Prometheus metric names to export (defaults to known EcoFlow metrics)",
    )
    p.add_argument("--mock", action="store_true", help="Generate synthetic data instead of querying Prometheus")
    p.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification for HTTPS Prometheus")
    p.add_argument("--bearer-token", type=str, default=None, help="Bearer token for Authorization header")
    p.add_argument("--basic-user", type=str, default=None, help="HTTP Basic auth username (e.g., Grafana Cloud instance ID)")
    p.add_argument("--basic-pass", type=str, default=None, help="HTTP Basic auth password or API key")
    p.add_argument("--basic-pass-file", type=str, default=None, help="Path to file containing HTTP Basic auth password/API key")
    p.add_argument("--host-header", type=str, default=None, help="Override HTTP Host header (useful when hitting an IP behind an ingress)")
    p.add_argument("--base-path", type=str, default=None, help="Path prefix if Prometheus is exposed under a subpath, e.g., /prometheus")
    p.add_argument("--label-selector", type=str, default=None, help="PromQL label selector to append to bare metric names, e.g., '{site=\"home\"}'")
    p.add_argument("--timeout", type=int, default=60, help="HTTP request timeout in seconds")
    p.add_argument("--chunk-days", type=int, default=7, help="Chunk size in days for query_range to avoid max samples limits")
    # Role mappings to adapt to custom metric names
    p.add_argument("--pv-metric", type=str, default=None, help="Metric name to treat as PV input (W)")
    p.add_argument("--load-metric", type=str, default=None, help="Metric name to treat as load (W)")
    p.add_argument("--grid-import-metric", type=str, default=None, help="Metric name to treat as grid import (W)")
    p.add_argument("--grid-export-metric", type=str, default=None, help="Metric name to treat as grid export (W)")
    p.add_argument("--soc-metric", type=str, default=None, help="Metric name to treat as battery state-of-charge (%)")
    p.add_argument("--percent-metrics", type=str, default=None, help="Comma-separated metric names to average instead of sum when combining series (e.g., percent metrics)")
    return p.parse_args(argv)


def load_toml_config(path: str) -> dict:
    if not tomllib:
        raise RuntimeError("tomllib not available; use Python 3.11+ or pass flags directly")
    with open(path, "rb") as f:
        return tomllib.load(f)


def resolve_env_config(env: Optional[str], explicit_path: Optional[str]) -> Optional[dict]:
    candidate: Optional[str] = None
    if explicit_path:
        candidate = explicit_path
    elif env:
        rel = os.path.join("config", f"prom_export.{env}.toml")
        if os.path.exists(rel):
            candidate = rel
    if candidate and os.path.exists(candidate):
        return load_toml_config(candidate)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Load environment config if provided
    cfg = resolve_env_config(args.env, args.config)

    def cfg_get(key, default=None):
        if cfg is None:
            return default
        return cfg.get(key, default)

    # Timezone: CLI wins, else config, else UTC
    tz_name = args.tz or cfg_get("tz", "UTC")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        print(f"ERROR: Unknown timezone: {tz_name}", file=sys.stderr)
        return 2

    # Parse start/end; if date-only, make them at midnight in tz; make end inclusive end-of-day
    def parse_dt(s: str) -> datetime:
        dt = dateparser.parse(s)
        if dt.tzinfo is None:
            dt = datetime(dt.year, dt.month, dt.day, tzinfo=tz)
        else:
            dt = dt.astimezone(tz)
        return dt

    start_dt = parse_dt(args.start)
    end_dt = parse_dt(args.end)

    if start_dt.time() == datetime(start_dt.year, start_dt.month, start_dt.day, tzinfo=tz).time() and \
       end_dt.time() == datetime(end_dt.year, end_dt.month, end_dt.day, tzinfo=tz).time():
        end_dt = end_dt + timedelta(days=1) - timedelta(seconds=1)

    # Determine Prometheus URL (required unless mock)
    prom_url = args.prom_url or cfg_get("prom_url")
    if not (args.mock or cfg_get("mock", False)) and not prom_url:
        print("ERROR: --prom-url is required unless --mock is used (or provide prom_url in config)", file=sys.stderr)
        return 2

    # Step/timeout/chunk (CLI wins; if CLI has defaults, allow config override for metrics and others)
    step_default = "60s"
    step = args.step if args.step != step_default else cfg_get("step", args.step)
    timeout = args.timeout if args.timeout != 60 else cfg_get("timeout", args.timeout)
    chunk_days = args.chunk_days if args.chunk_days != 7 else cfg_get("chunk_days", args.chunk_days)

    # Output root directory
    out_dir_root_default = "out"
    out_dir_root = args.out_dir if args.out_dir != out_dir_root_default else cfg_get("out_dir", args.out_dir)

    ensure_out_dir(out_dir_root)

    # Metrics map: start from CLI, but if equal to default list and config provides metrics, use config
    default_metrics_csv = ",".join(DEFAULT_METRICS_MAP.keys())
    metrics_csv = args.metrics
    if cfg and cfg.get("metrics") and metrics_csv == default_metrics_csv:
        metrics_csv = cfg["metrics"]
    metric_names = [m.strip() for m in metrics_csv.split(",") if m.strip()]
    metrics_map: Dict[str, str] = {m: DEFAULT_METRICS_MAP.get(m, m) for m in metric_names}

    # Roles: CLI wins, else config
    roles = {
        "pv": args.pv_metric or (cfg_get("roles", {}) or {}).get("pv"),
        "load": args.load_metric or (cfg_get("roles", {}) or {}).get("load"),
        "grid_import": args.grid_import_metric or (cfg_get("roles", {}) or {}).get("grid_import"),
        "grid_export": args.grid_export_metric or (cfg_get("roles", {}) or {}).get("grid_export"),
        "soc": args.soc_metric or (cfg_get("roles", {}) or {}).get("soc"),
    }

    # Percent metrics extra
    percent_metrics_extra = None
    pm_csv = args.percent_metrics or cfg_get("percent_metrics")
    if pm_csv:
        percent_metrics_extra = [m.strip() for m in pm_csv.split(',') if m.strip()]

    # Connectivity flags
    insecure = args.insecure or bool(cfg_get("insecure", False))
    base_path = args.base_path or cfg_get("base_path")
    host_header = args.host_header or cfg_get("host_header")
    label_selector = args.label_selector or cfg_get("label_selector")

    # Bearer token: CLI > env > token file
    bearer_token: Optional[str] = args.bearer_token or os.environ.get("PROM_BEARER_TOKEN")
    token_file = cfg_get("bearer_token_file") or os.environ.get("PROM_BEARER_TOKEN_FILE")
    if not bearer_token and token_file and os.path.exists(token_file):
        try:
            with open(token_file, "r", encoding="utf-8") as f:
                bearer_token = f.read().strip()
        except Exception:
            pass

    # Basic auth resolution: CLI > env > file
    basic_user: Optional[str] = args.basic_user or cfg_get("basic_user") or os.environ.get("PROM_BASIC_USER")
    basic_pass: Optional[str] = args.basic_pass or os.environ.get("PROM_BASIC_PASS")
    if not basic_pass:
        basic_pass = cfg_get("basic_pass")
    basic_pass_file = args.basic_pass_file or cfg_get("basic_pass_file") or os.environ.get("PROM_BASIC_PASS_FILE")
    if not basic_pass and basic_pass_file and os.path.exists(basic_pass_file):
        try:
            with open(basic_pass_file, "r", encoding="utf-8") as f:
                basic_pass = f.read().strip()
        except Exception:
            pass

    try:
        _, artifacts, base_out_dir = run_export(
            prom_url=prom_url,
            start=start_dt,
            end=end_dt,
            step=step,
            tz=tz,
            out_dir=out_dir_root,
            metrics_map=metrics_map,
            use_mock=args.mock or bool(cfg_get("mock", False)),
            verify_tls=not insecure,
            bearer_token=bearer_token,
            host_header=host_header,
            label_selector=label_selector,
            base_path=base_path,
            timeout=timeout,
            chunk_days=chunk_days,
            roles=roles,
            percent_metrics_extra=percent_metrics_extra,
            environment=args.env or cfg_get("environment"),
            basic_user=basic_user,
            basic_pass=basic_pass,
        )
    except requests.HTTPError as e:
        print(f"HTTP error from Prometheus: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(json.dumps({"ok": True, "out_dir": base_out_dir, "artifacts": artifacts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
