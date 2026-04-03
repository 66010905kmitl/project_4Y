# ﻿!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations   

import argparse   
import json
from pathlib import Path   
import numpy as np   
import pandas as pd   
import matplotlib.pyplot as plt   
from matplotlib.patches import Rectangle   
from sklearn.metrics import mean_absolute_error, mean_squared_error   

try:   
    from xgboost import XGBRegressor   
except Exception as exc:   
    raise ImportError("xgboost is required. Install with: pip install xgboost") from exc   

def _load_get_xgb_params():
    def _params():
        return {
            "n_estimators": 400,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": -1,
        }
    return _params


get_xgb_params = _load_get_xgb_params()


# ----------------------------
# Defaults
# ----------------------------
DEFAULT_INPUT = "prepared_training_data/all_sources_raw_single.csv"
DEFAULT_OUTDIR = Path("map_output")

DEFAULT_TARGET_DAY = "2025-01-01"
DEFAULT_TRAIN_START = "2020-01-01"
DEFAULT_TRAIN_END = "2024-12-31 23:59:59"

# Asia box used in your plots
ASIA_LAT_MIN, ASIA_LAT_MAX = -10.0, 55.0
ASIA_LON_MIN, ASIA_LON_MAX = 60.0, 150.0

MAP_SAMPLE_POINTS = 2000
ASIA_MAP_FILE = "asia_control_frame_map.png"
TARGET_SCALE = 1.0e12
DENSITY_MIN = 0.0
DENSITY_MAX = 1.0e-6
TEC_ABS_MAX = 1.0e4

# Feature engineering
LAG_STEPS = [1, 2, 3, 6, 12, 24, 48]
ROLL_WINDOWS = [3, 6, 12, 24]


# ----------------------------
# Plot helpers
# ----------------------------
def _load_world_geometry():
    try:   
        import geopandas as gpd   
    except Exception:   
        return None, None   

    world = None
    try:   
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    except Exception:   
        shp = Path("_geodata_cache") / "ne_110m_admin_0_countries" / "ne_110m_admin_0_countries.shp"
        if shp.exists():   
            world = gpd.read_file(shp)
    return world, gpd   


def plot_control_frame_map(
    df_points_target_day: pd.DataFrame,
    df_points_sampled: pd.DataFrame,
    out_path: Path,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#f2f5f7")

    world, gpd = _load_world_geometry()
    if world is not None and gpd is not None:   
        view = world.cx[(lon_min - 10.0):(lon_max + 10.0), (lat_min - 10.0):(lat_max + 10.0)]
        if len(view) > 0:   
            view.plot(ax=ax, color="#e1e6ea", edgecolor="#9aa4ad", linewidth=0.5, zorder=1)

    rect = Rectangle(
        (lon_min, lat_min),
        lon_max - lon_min,
        lat_max - lat_min,
        fill=False,
        edgecolor="#d62728",
        linewidth=2.0,
        linestyle="--",
        zorder=3,
    )
    ax.add_patch(rect)   

    if not df_points_sampled.empty:   
        ax.scatter(   
            df_points_sampled["lon"],
            df_points_sampled["lat"],
            s=8,
            c="#6c757d",
            alpha=0.35,
            label=f"Sampled points (n={len(df_points_sampled)})",
            zorder=2,
        )

    if not df_points_target_day.empty:   
        ax.scatter(   
            df_points_target_day["lon"],
            df_points_target_day["lat"],
            s=18,
            c="#1f77b4",
            alpha=0.9,
            label="Target day points",
            zorder=4,
        )

    ax.set_xlim(lon_min - 8.0, lon_max + 8.0)   
    ax.set_ylim(lat_min - 8.0, lat_max + 8.0)   
    ax.set_xlabel("Longitude")   
    ax.set_ylabel("Latitude")   
    ax.set_title(title)   
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()   
    fig.savefig(out_path, dpi=200)
    plt.close(fig)   


def sample_points_spread(
    df_points: pd.DataFrame,
    n_points: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    lat_bins: int = 16,
    lon_bins: int = 18,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sample map points with spatial balancing so dense tracks do not dominate.
    """
    if df_points.empty:   
        return df_points.copy()   

    n = min(int(n_points), len(df_points))
    if n <= 0:   
        return df_points.iloc[0:0].copy()   

    work = df_points.copy()
    lat_edges = np.linspace(lat_min, lat_max, lat_bins + 1)
    lon_edges = np.linspace(lon_min, lon_max, lon_bins + 1)
    work["_lat_bin"] = pd.cut(work["lat"], bins=lat_edges, include_lowest=True, labels=False)
    work["_lon_bin"] = pd.cut(work["lon"], bins=lon_edges, include_lowest=True, labels=False)
    work["_cell"] = work["_lat_bin"].astype("Int64").astype(str) + "_" + work["_lon_bin"].astype("Int64").astype(str)

#     Inverse-density weights: points in crowded cells are less likely to be picked.
    cell_count = work["_cell"].value_counts()
    w = work["_cell"].map(cell_count).astype(float).rdiv(1.0)
    w = w / w.sum()

    sampled = work.sample(n=n, replace=False, weights=w, random_state=random_state)
    return sampled[["lat", "lon"]].reset_index(drop=True)   


def save_evaluation_plots(
    df_eval: pd.DataFrame,
    metrics: dict,
    actual_pred_path: Path,
    error_path: Path,
    horizon_hours: int,
    title_prefix: str,
    target_label: str,
    actual_col: str = "actual_value",
    pred_col: str = "pred_value",
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_eval["target_time"], df_eval[actual_col], label=f"Actual {target_label} ({title_prefix})", linewidth=1.5)
    ax.plot(df_eval["target_time"], df_eval[pred_col], label=f"Predicted {target_label} (+{horizon_hours}h)", linewidth=1.2)
    ax.set_title(f"{title_prefix} {target_label}: Actual vs Predicted (+{horizon_hours}h)")   
    ax.set_xlabel("UTC Time")   
    ax.set_ylabel(target_label)   
    ax.grid(alpha=0.3)
    ax.legend()   
    txt = (
        f"MAE={metrics['MAE_percent']:.2f}% | "
        f"RMSE={metrics['RMSE_percent']:.2f}% | "
        f"MAPE={metrics['MAPE_percent']:.2f}%"
    )
    ax.text(0.01, 0.98, txt, transform=ax.transAxes, va="top", ha="left", fontsize=10)
    fig.tight_layout()   
    fig.savefig(actual_pred_path, dpi=180)
    plt.close(fig)   

    fig, ax = plt.subplots(figsize=(12, 4))
    err = df_eval[pred_col] - df_eval[actual_col]
    ax.plot(df_eval["target_time"], err, color="#d62728", linewidth=1.1)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title(f"{target_label} Prediction Error (Pred - Actual), +{horizon_hours}h")   
    ax.set_xlabel("UTC Time")   
    ax.set_ylabel(f"{target_label} Error")   
    ax.grid(alpha=0.3)
    fig.tight_layout()   
    fig.savefig(error_path, dpi=180)
    plt.close(fig)   


# ----------------------------
# Data prep
# ----------------------------
def load_csv(input_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    col_lut = {c.lower(): c for c in df.columns}

    def pick_col(candidates: list[str]) -> str | None:
        for k in candidates:   
            if k.lower() in col_lut:   
                return col_lut[k.lower()]   
        return None   

    def assign_if_found(target: str, candidates: list[str]) -> None:
        found = pick_col(candidates)
        if found is not None and found != target:
            df[target] = df[found]

    # Canonicalize multiple source schemas, including the prepared single-file schema.
    assign_if_found("lat", ["lat", "latitude", "latitude_deg", "geo_lat", "geodetic_lat", "latitude_deg_mean", "station_latitude_deg"])
    assign_if_found("lon", ["lon", "longitude", "longitude_deg", "geo_lon", "geodetic_lon", "longitude_deg_mean", "station_longitude_deg"])
    assign_if_found("density", ["density", "rho", "rho_mean", "neutral_density", "density_mean"])
    assign_if_found("tec", ["tec", "tec_tecu", "vtec", "stec", "stec_tecu", "code_stec_tecu_mean"])
    assign_if_found("phase_geometry_free_m", ["phase_geometry_free_m", "phase_geometry_free_m_mean"])
    assign_if_found("Kp", ["Kp", "kp", "kp_3h"])
    assign_if_found("ap", ["ap", "ap_3h"])
    assign_if_found("Ap", ["Ap", "ap_daily"])
    assign_if_found("F107", ["F107", "f107", "f107obs"])
    assign_if_found("F107adj", ["F107adj", "f107adj"])
    assign_if_found("altitude_m", ["altitude_m", "altitude_m_mean", "station_altitude_m"])
    assign_if_found("local_solar_time_hours", ["local_solar_time_hours"])
    assign_if_found("validity_flag", ["validity_flag", "validity_flag_good_fraction"])
    assign_if_found("gps_sat_count", ["gps_sat_count"])
    assign_if_found("gps_sat_count_code_stec", ["gps_sat_count_code_stec"])
    assign_if_found("gps_sat_count_phase_gf", ["gps_sat_count_phase_gf"])
    assign_if_found("signal_s1_mean", ["signal_s1_mean"])
    assign_if_found("signal_s2_mean", ["signal_s2_mean"])
    assign_if_found("n_samples", ["n_samples", "density_count", "gps_sat_count_code_stec", "gps_sat_count"])

    # Build sample_time_utc from common datetime schemas
    if "sample_time_utc" not in df.columns:   
        dt_col = pick_col(["sample_time_utc", "time_utc", "datetime_utc", "timestamp_utc", "utc_datetime"])
        date_col = pick_col(["day_utc", "date_utc", "date", "day"])
        time_col = pick_col(["time_hms_utc", "time_utc", "time_hms", "time"])

        parsed = None
        if dt_col is not None:   
            s = df[dt_col].astype(str).str.strip()
            parsed_try = pd.to_datetime(s, utc=True, errors="coerce")
            if parsed_try.notna().mean() > 0.8:   
                parsed = parsed_try

        if parsed is None and date_col is not None and time_col is not None:   
            day_s = df[date_col].astype(str).str.strip()
            time_s = df[time_col].astype(str).str.strip()
            combo = day_s + " " + time_s
            for fmt in ("%Y%m%d %H:%M:%S", "%Y%m%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):   
                parsed_try = pd.to_datetime(combo, format=fmt, utc=True, errors="coerce")
                if parsed_try.notna().mean() > 0.8:   
                    parsed = parsed_try
                    break   

        if parsed is None and date_col is not None:   
            parsed_try = pd.to_datetime(df[date_col].astype(str).str.strip(), utc=True, errors="coerce")
            if parsed_try.notna().mean() > 0.8:   
                parsed = parsed_try

        if parsed is None:   
            raise ValueError(   
                "Could not build sample_time_utc from this source. "
                "Expected one of [sample_time_utc/time_utc/datetime_utc] or [date/day + time] columns."
            )
        df["sample_time_utc"] = parsed
    else:   
        df["sample_time_utc"] = pd.to_datetime(df["sample_time_utc"], utc=True, errors="coerce")

#     Minimal required columns for this model family
    missing = [c for c in ["sample_time_utc", "lat", "lon"] if c not in df.columns]
    if missing:   
        raise ValueError(   
            f"Source schema is missing required columns for this model: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    numeric_candidates = [
        "lat",
        "lon",
        "density",
        "tec",
        "phase_geometry_free_m",
        "Kp",
        "ap",
        "Ap",
        "F107",
        "F107adj",
        "altitude_m",
        "local_solar_time_hours",
        "validity_flag",
        "gps_sat_count",
        "gps_sat_count_code_stec",
        "gps_sat_count_phase_gf",
        "signal_s1_mean",
        "signal_s2_mean",
        "n_samples",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["sample_time_utc", "lat", "lon"]).copy()
    df = df.sort_values("sample_time_utc").reset_index(drop=True)

    if "n_samples" not in df.columns:   
        df["n_samples"] = 1

    if "log10_density" not in df.columns:   
        df["log10_density"] = np.nan
        if "density" in df.columns:
            pos = df["density"] > 0
            df.loc[pos, "log10_density"] = np.log10(df.loc[pos, "density"])

    if "log10_tec" not in df.columns:
        df["log10_tec"] = np.nan
        if "tec" in df.columns:
            pos = df["tec"] > 0
            df.loc[pos, "log10_tec"] = np.log10(df.loc[pos, "tec"])

    return df   


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["sample_time_utc"]
    df["hour"] = t.dt.hour
    df["dayofyear"] = t.dt.dayofyear
    df["month"] = t.dt.month
    df["year"] = t.dt.year
    df["sin_hour"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["sin_doy"] = np.sin(2.0 * np.pi * df["dayofyear"] / 366.0)
    df["cos_doy"] = np.cos(2.0 * np.pi * df["dayofyear"] / 366.0)
    return df   


def resample_input_data(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if not interval or str(interval).lower() == "none":   
        return df   

    out = df.copy()
    out["sample_time_utc"] = pd.to_datetime(out["sample_time_utc"], utc=True, errors="coerce")
    out = out.dropna(subset=["sample_time_utc"]).sort_values("sample_time_utc")
    out["sample_time_utc"] = out["sample_time_utc"].dt.floor(interval)

    agg: dict[str, str] = {}
    for c in [
        "lat",
        "lon",
        "density",
        "tec",
        "phase_geometry_free_m",
        "Kp",
        "ap",
        "Ap",
        "F107",
        "F107adj",
        "m_SC",
        "A_head",
        "validity_flag",
        "altitude_m",
        "local_solar_time_hours",
        "gps_sat_count",
        "gps_sat_count_code_stec",
        "gps_sat_count_phase_gf",
        "signal_s1_mean",
        "signal_s2_mean",
    ]:
        if c in out.columns:
            agg[c] = "mean"

    if "n_samples" in out.columns:
        agg["n_samples"] = "sum"

    out = out.groupby("sample_time_utc", as_index=False).agg(agg)

#     Rebuild transformed columns after resampling
    out["log10_density"] = np.nan
    if "density" in out.columns:
        pos = out["density"] > 0
        out.loc[pos, "log10_density"] = np.log10(out.loc[pos, "density"])

    out["log10_tec"] = np.nan
    if "tec" in out.columns:
        pos = out["tec"] > 0
        out.loc[pos, "log10_tec"] = np.log10(out.loc[pos, "tec"])

    return out.sort_values("sample_time_utc").reset_index(drop=True)   


def add_lag_and_roll_features(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy().sort_values("sample_time_utc").reset_index(drop=True)

    for lag in LAG_STEPS:   
        if "density" in df.columns:
            df[f"density_lag_{lag}"] = df["density"].shift(lag)
        if "tec" in df.columns:
            df[f"tec_lag_{lag}"] = df["tec"].shift(lag)
        if "Kp" in df.columns:   
            df[f"Kp_lag_{lag}"] = df["Kp"].shift(lag)

    for w in ROLL_WINDOWS:   
        if "density" in df.columns:
            df[f"density_roll_mean_{w}"] = df["density"].shift(1).rolling(window=w, min_periods=w).mean()
            df[f"density_roll_std_{w}"] = df["density"].shift(1).rolling(window=w, min_periods=w).std()
        if "tec" in df.columns:
            df[f"tec_roll_mean_{w}"] = df["tec"].shift(1).rolling(window=w, min_periods=w).mean()
            df[f"tec_roll_std_{w}"] = df["tec"].shift(1).rolling(window=w, min_periods=w).std()

    return df   


def infer_step_hours(df: pd.DataFrame) -> float:
    dt_hours = df["sample_time_utc"].sort_values().diff().dt.total_seconds().div(3600.0)
    dt_hours = dt_hours[(dt_hours > 0) & np.isfinite(dt_hours)]
    if dt_hours.empty:   
        raise RuntimeError("Cannot infer sampling interval from sample_time_utc.")   
    return float(dt_hours.median())   


def get_target_config(target_variable: str) -> dict[str, object]:
    if target_variable == "density":
        return {
            "column": "density",
            "label": "Density",
            "scale": TARGET_SCALE,
            "min": DENSITY_MIN,
            "max": DENSITY_MAX,
        }
    if target_variable == "tec":
        return {
            "column": "tec",
            "label": "TEC",
            "scale": 1.0,
            "min": None,
            "max": TEC_ABS_MAX,
        }
    raise ValueError(f"Unsupported target_variable: {target_variable}")


def apply_target_filter(df: pd.DataFrame, target_variable: str) -> pd.DataFrame:
    config = get_target_config(target_variable)
    target_col = str(config["column"])

    if target_col not in df.columns:
        raise ValueError(
            f"Input data does not contain the target column '{target_col}' for target_variable='{target_variable}'."
        )

    out = df.copy()
    out = out.dropna(subset=["sample_time_utc", "lat", "lon", target_col]).copy()

    if target_variable == "density":
        out = out.loc[(out[target_col] > DENSITY_MIN) & (out[target_col] < DENSITY_MAX)].copy()
    elif target_variable == "tec":
        out = out.loc[np.abs(out[target_col]) < TEC_ABS_MAX].copy()

    return out.sort_values("sample_time_utc").reset_index(drop=True)


def build_target_strict_shift(
    df: pd.DataFrame,
    target_column: str,
    horizon_hours: int,
    gap_tolerance_hours: float,
) -> pd.DataFrame:
    
    df = df.copy().sort_values("sample_time_utc").reset_index(drop=True)

    step_hours = infer_step_hours(df)
    horizon_steps = max(1, int(round(horizon_hours / step_hours)))

    df["target_time_intended"] = df["sample_time_utc"] + pd.Timedelta(hours=horizon_hours)
    df["target_actual_time"] = df["sample_time_utc"].shift(-horizon_steps)
    df["target_value_tplus"] = df[target_column].shift(-horizon_steps)

    lead_hours = (df["target_actual_time"] - df["sample_time_utc"]).dt.total_seconds() / 3600.0
    df["lead_hours_actual"] = lead_hours

#     keep only rows where next sample is really ~horizon (within tolerance)
    ok = lead_hours.between(horizon_hours - gap_tolerance_hours, horizon_hours + gap_tolerance_hours)
    df = df.loc[ok].copy()
    return df   


def build_target_asof(
    df: pd.DataFrame,
    target_column: str,
    horizon_hours: int,
    asof_tolerance_hours: float,
) -> pd.DataFrame:
    
    df = df.copy().sort_values("sample_time_utc").reset_index(drop=True)

    df["target_time_intended"] = df["sample_time_utc"] + pd.Timedelta(hours=horizon_hours)

    future = df[["sample_time_utc", target_column]].rename(
        columns={"sample_time_utc": "target_actual_time", target_column: "target_value_tplus"}
    )

    out = pd.merge_asof(
        df.sort_values("target_time_intended"),   
        future.sort_values("target_actual_time"),   
        left_on="target_time_intended",
        right_on="target_actual_time",
        direction="forward",
        tolerance=pd.Timedelta(hours=asof_tolerance_hours),
    ).sort_values("sample_time_utc").reset_index(drop=True)

    out["lead_hours_actual"] = (out["target_actual_time"] - out["sample_time_utc"]).dt.total_seconds() / 3600.0
    return out   


def filter_region(df: pd.DataFrame, region: str) -> tuple[pd.DataFrame, dict]:
    
    if region == "world":   
        return df, {"name": "World"}   

    if region == "asia":   
        lat_min, lat_max = ASIA_LAT_MIN, ASIA_LAT_MAX
        lon_min, lon_max = ASIA_LON_MIN, ASIA_LON_MAX
        name = "Asia"
    else:   
        raise ValueError("region must be one of: world, asia")   

    m = df["lat"].between(lat_min, lat_max) & df["lon"].between(lon_min, lon_max)
    meta = {"name": name, "lat_min": lat_min, "lat_max": lat_max, "lon_min": lon_min, "lon_max": lon_max}
    return df.loc[m].copy(), meta   


def pick_feature_columns(
    df: pd.DataFrame,
    use_lead_feature: bool,
    target_variable: str,
    use_tec_feature: bool,
    use_density_cross_feature: bool,
) -> list[str]:
    common_features = [
        "lat",
        "lon",
        "n_samples",
        "Kp",
        "ap",
        "Ap",
        "F107",
        "F107adj",
        "altitude_m",
        "local_solar_time_hours",
        "validity_flag",
        "hour",
        "dayofyear",
        "month",
        "year",
        "sin_hour",
        "cos_hour",
        "sin_doy",
        "cos_doy",
    ]

    density_features = ["density", "log10_density"]
    density_features += [c for c in df.columns if c.startswith("density_lag_")]
    density_features += [c for c in df.columns if c.startswith("density_roll_")]

    tec_features = [
        "tec",
        "log10_tec",
        "gps_sat_count",
        "gps_sat_count_code_stec",
        "gps_sat_count_phase_gf",
        "phase_geometry_free_m",
        "signal_s1_mean",
        "signal_s2_mean",
    ]
    tec_features += [c for c in df.columns if c.startswith("tec_lag_")]
    tec_features += [c for c in df.columns if c.startswith("tec_roll_")]

    eng_features = [c for c in df.columns if c.startswith("Kp_lag_")]

    cols = [c for c in (common_features + eng_features) if c in df.columns]

    if target_variable == "density" or use_density_cross_feature:
        cols += [c for c in density_features if c in df.columns]
    if target_variable == "tec" or use_tec_feature:
        cols += [c for c in tec_features if c in df.columns]

    if use_lead_feature and "lead_hours_actual" in df.columns:   
        cols.append("lead_hours_actual")   

    return list(dict.fromkeys(cols))


def build_training_report(
    args: argparse.Namespace,
    feature_cols: list[str],
    target_variable: str,
    target_column: str,
    target_label: str,
    use_lead: bool,
    train_rows: int,
    test_rows: int,
    metrics: dict | None,
) -> dict[str, object]:
    safe_metrics = None
    if metrics is not None:
        safe_metrics = {
            k: (None if pd.isna(v) else float(v))
            for k, v in metrics.items()
        }

    return {
        "input": args.input,
        "target_variable": target_variable,
        "target_column": target_column,
        "target_label": target_label,
        "region": args.region,
        "mode": args.mode,
        "horizon_hours": args.horizon,
        "resample": args.resample,
        "train_start": args.train_start,
        "train_end": args.train_end,
        "target_day": args.target_day,
        "target_days": args.target_days,
        "use_lead_feature": bool(use_lead),
        "use_tec_feature": bool(args.use_tec_feature),
        "use_density_cross_feature": bool(args.use_density_cross_feature),
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "xgb_params": get_xgb_params(),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "metrics": safe_metrics,
    }


def classify_feature_group(feature_name: str) -> str:
    if "lag_" in feature_name:
        return "lag"
    if "roll_" in feature_name:
        return "rolling"
    if feature_name in {"Kp", "ap", "Ap", "F107", "F107adj"} or feature_name.startswith("Kp_"):
        return "space_weather"
    if feature_name in {"density", "log10_density"} or feature_name.startswith("density_"):
        return "density"
    if (
        feature_name in {"tec", "log10_tec", "phase_geometry_free_m", "gps_sat_count", "gps_sat_count_code_stec", "gps_sat_count_phase_gf", "signal_s1_mean", "signal_s2_mean"}
        or feature_name.startswith("tec_")
    ):
        return "tec"
    if feature_name in {"lat", "lon", "altitude_m", "local_solar_time_hours", "validity_flag"}:
        return "position_orbit"
    if feature_name in {"hour", "dayofyear", "month", "year", "sin_hour", "cos_hour", "sin_doy", "cos_doy", "lead_hours_actual"}:
        return "time"
    return "other"


def build_feature_importance_df(model: XGBRegressor, feature_cols: list[str]) -> pd.DataFrame:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        importances = np.zeros(len(feature_cols), dtype=float)
    df = pd.DataFrame({"feature": feature_cols, "importance": np.asarray(importances, dtype=float)})
    df["feature_group"] = df["feature"].map(classify_feature_group)
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def save_feature_importance_plot(
    importance_df: pd.DataFrame,
    out_path: Path,
    title: str,
    top_n: int = 20,
    only_lag_roll: bool = False,
) -> None:
    plot_df = importance_df.copy()
    if only_lag_roll:
        plot_df = plot_df[plot_df["feature_group"].isin(["lag", "rolling"])].copy()
    plot_df = plot_df.head(top_n).copy()

    if plot_df.empty:
        return

    plot_df = plot_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(plot_df))))
    ax.barh(plot_df["feature"], plot_df["importance"], color="#1f77b4")
    ax.set_xlabel("XGBoost Feature Importance")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_combined_metrics_plot(results: list[dict[str, object]], out_path: Path) -> None:
    if not results:
        return

    metric_names = ["MAE_percent", "RMSE_percent", "MAPE_percent"]
    labels = ["MAE %", "RMSE %", "MAPE %"]
    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, result in enumerate(results):
        metrics = result["metrics"]
        values = [metrics.get(name, np.nan) for name in metric_names]
        offset = (idx - (len(results) - 1) / 2.0) * width
        ax.bar(x + offset, values, width=width, label=str(result["target_label"]))

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent Error")
    ax.set_title("Density vs TEC Model Error Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ----------------------------
# Model / metrics
# ----------------------------
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    model = XGBRegressor(**get_xgb_params())
    model.fit(X_train, y_train)   
    return model   


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0 if np.any(nonzero) else np.nan
    denom = np.mean(np.abs(y_true[nonzero])) if np.any(nonzero) else np.nan
    mae_pct = (mae / denom) * 100.0 if np.isfinite(denom) and denom > 0 else np.nan
    rmse_pct = (rmse / denom) * 100.0 if np.isfinite(denom) and denom > 0 else np.nan
    return {   
        "MAE_percent": mae_pct,
        "RMSE_percent": rmse_pct,
        "MAPE_percent": mape,
    }


# ----------------------------
# Main
# ----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=DEFAULT_INPUT, help="Input CSV path")
    p.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="Output directory")
    p.add_argument("--resample", default="10min", help="Input resample cadence before modeling, e.g. 10min, 1H, none")
    p.add_argument("--target-day", default=DEFAULT_TARGET_DAY, help="Target day for evaluation (YYYY-MM-DD)")
    p.add_argument("--target-days", type=int, default=3, help="Number of consecutive days to evaluate from --target-day")
    p.add_argument("--train-start", default=DEFAULT_TRAIN_START, help="Train start datetime (UTC)")
    p.add_argument("--train-end", default=DEFAULT_TRAIN_END, help="Train end datetime (UTC)")
    p.add_argument("--target-variable", choices=["density", "tec", "both"], default="both", help="Prediction target to train with XGB")
    p.add_argument("--use-tec-feature", action="store_true", help="Include TEC-based features when target is density")
    p.add_argument("--use-density-cross-feature", action="store_true", help="Include density-based features when target is TEC")

    p.add_argument("--region", choices=["world", "asia"], default="asia", help="Region used for training/eval filter")
    p.add_argument("--mode", choices=["strict", "asof"], default="asof", help="Target build mode")
    p.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours")

#     Fix A: strict gap tolerance
    p.add_argument("--gap-tol", type=float, default=1.5, help="Strict mode: allowable +/- hours around horizon")

#     Fix C: asof tolerance & lead feature
    p.add_argument("--asof-tol", type=float, default=18.0, help="Asof mode: tolerance hours to find next available")
    p.add_argument("--use-lead-feature", action="store_true", help="Include lead_hours_actual as a feature (recommended for asof)")

    return p.parse_args()   


def run_training_for_target(args: argparse.Namespace, target_variable: str) -> dict[str, object]:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    target_cfg = get_target_config(target_variable)
    target_col = str(target_cfg["column"])
    target_label = str(target_cfg["label"])
    target_scale = float(target_cfg["scale"])

    df = load_csv(args.input)
    df = apply_target_filter(df, target_variable)
    df = resample_input_data(df, args.resample)
    df = add_time_features(df)
    df = add_lag_and_roll_features(df)

    if args.mode == "strict":
        sup = build_target_strict_shift(
            df,
            target_column=target_col,
            horizon_hours=args.horizon,
            gap_tolerance_hours=args.gap_tol,
        )
        use_lead = bool(args.use_lead_feature)
    else:
        sup = build_target_asof(
            df,
            target_column=target_col,
            horizon_hours=args.horizon,
            asof_tolerance_hours=args.asof_tol,
        )
        use_lead = True

    feature_cols = pick_feature_columns(
        sup,
        use_lead_feature=use_lead,
        target_variable=target_variable,
        use_tec_feature=bool(args.use_tec_feature),
        use_density_cross_feature=bool(args.use_density_cross_feature),
    )
    keep = ["sample_time_utc", "target_time_intended", "target_actual_time", "target_value_tplus", "lat", "lon"] + feature_cols
    keep = list(dict.fromkeys(keep))
    sup = sup[keep].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    if sup.empty:
        raise RuntimeError(f"No supervised rows after feature engineering and target build for target='{target_variable}'.")

    sup_region, meta = filter_region(sup, args.region)
    if len(sup_region) < 200:
        raise RuntimeError(
            f"Not enough rows in region={args.region} after supervised build for target='{target_variable}': {len(sup_region)} rows. "
            "Try region=world, or use mode=asof with --use-lead-feature, or widen region."
        )

    if args.target_days < 1:
        raise ValueError("--target-days must be >= 1")

    target_day_start = pd.Timestamp(args.target_day, tz="UTC")
    target_day_end = target_day_start + pd.Timedelta(days=args.target_days) - pd.Timedelta(seconds=1)
    target_day_last = (target_day_start + pd.Timedelta(days=args.target_days - 1)).strftime("%Y-%m-%d")
    target_range_tag = f"{args.target_day}_to_{target_day_last}" if args.target_days > 1 else args.target_day

    train_start = pd.Timestamp(args.train_start, tz="UTC")
    train_end = pd.Timestamp(args.train_end, tz="UTC")
    m_train = sup_region["target_actual_time"].between(train_start, train_end)
    m_test = sup_region["target_actual_time"].between(target_day_start, target_day_end)

    X_train = sup_region.loc[m_train, feature_cols].copy()
    y_train = sup_region.loc[m_train, "target_value_tplus"].copy()
    X_test = sup_region.loc[m_test, feature_cols].copy()
    y_test = sup_region.loc[m_test, "target_value_tplus"].copy()

    if X_train.empty:
        raise RuntimeError(f"Training window is empty for target='{target_variable}'. Check --train-start/--train-end.")
    if X_test.empty:
        raise RuntimeError(
            f"Target window has no rows to predict for target='{target_variable}' in this region. "
            "Check --target-day/--target-days or region."
        )

    y_train_scaled = y_train * target_scale
    model = train_model(X_train, y_train_scaled)
    y_pred = model.predict(X_test) / target_scale
    metrics = calc_metrics(y_test.to_numpy(), y_pred)
    safe_metrics = {k: (None if pd.isna(v) else float(v)) for k, v in metrics.items()}

    df_eval = pd.DataFrame(
        {
            "base_time_utc": sup_region.loc[m_test, "sample_time_utc"].reset_index(drop=True),
            "target_time_intended": sup_region.loc[m_test, "target_time_intended"].reset_index(drop=True),
            "target_time": sup_region.loc[m_test, "target_actual_time"].reset_index(drop=True),
            "actual_value": y_test.reset_index(drop=True),
            "pred_value": y_pred,
        }
    )
    df_eval["lead_hours_actual"] = ((df_eval["target_time"] - df_eval["base_time_utc"]).dt.total_seconds() / 3600.0)
    df_eval["actual_label"] = target_label
    df_eval["target_variable"] = target_variable
    df_eval["abs_error"] = (df_eval["pred_value"] - df_eval["actual_value"]).abs()
    df_eval["pct_error"] = np.where(
        np.abs(df_eval["actual_value"]) > 0,
        df_eval["abs_error"] / np.abs(df_eval["actual_value"]) * 100.0,
        np.nan,
    )

    tag = f"{meta['name'].lower()}_{target_variable}_{args.mode}_h{args.horizon}"
    out_eval = outdir / f"{tag}_eval_actual_vs_pred_{target_range_tag}.csv"
    out_metrics = outdir / f"{tag}_metrics_{target_range_tag}.csv"
    out_plot = outdir / f"{tag}_actual_vs_pred_{target_range_tag}.png"
    out_err_plot = outdir / f"{tag}_error_{target_range_tag}.png"
    out_report = outdir / f"{tag}_training_report_{target_range_tag}.json"
    out_feature_csv = outdir / f"{tag}_feature_importance_{target_range_tag}.csv"
    out_feature_plot = outdir / f"{tag}_feature_importance_{target_range_tag}.png"
    out_lag_plot = outdir / f"{tag}_lag_roll_importance_{target_range_tag}.png"

    importance_df = build_feature_importance_df(model, feature_cols)
    importance_df.to_csv(out_feature_csv, index=False)

    save_evaluation_plots(
        df_eval,
        metrics,
        out_plot,
        out_err_plot,
        horizon_hours=args.horizon,
        title_prefix=meta["name"],
        target_label=target_label,
    )
    save_feature_importance_plot(
        importance_df,
        out_feature_plot,
        title=f"{target_label} Feature Importance (Top 20)",
        top_n=20,
        only_lag_roll=False,
    )
    save_feature_importance_plot(
        importance_df,
        out_lag_plot,
        title=f"{target_label} Lag/Roll Feature Importance",
        top_n=20,
        only_lag_roll=True,
    )

    out_map = None
    if args.region != "world":
        sampled_for_map = sample_points_spread(
            sup_region[["lat", "lon"]],
            n_points=MAP_SAMPLE_POINTS,
            lat_min=meta["lat_min"],
            lat_max=meta["lat_max"],
            lon_min=meta["lon_min"],
            lon_max=meta["lon_max"],
            random_state=42,
        )
        target_points = sup_region.loc[m_test, ["lat", "lon"]].copy()
        out_map = outdir / f"{tag}_map.png"
        plot_control_frame_map(
            df_points_target_day=target_points,
            df_points_sampled=sampled_for_map,
            out_path=out_map,
            lat_min=meta["lat_min"],
            lat_max=meta["lat_max"],
            lon_min=meta["lon_min"],
            lon_max=meta["lon_max"],
            title=f"{meta['name']} Control Frame Used for Filtering ({target_label}, {args.mode})",
        )

    report_data = build_training_report(
        args=args,
        feature_cols=feature_cols,
        target_variable=target_variable,
        target_column=target_col,
        target_label=target_label,
        use_lead=use_lead,
        train_rows=len(X_train),
        test_rows=len(X_test),
        metrics=metrics,
    )
    report_data["top_feature_importance"] = importance_df.head(15).to_dict(orient="records")
    report_data["output_files"] = {
        "eval_csv": str(out_eval),
        "metrics_csv": str(out_metrics),
        "actual_vs_pred_plot": str(out_plot),
        "error_plot": str(out_err_plot),
        "feature_importance_csv": str(out_feature_csv),
        "feature_importance_plot": str(out_feature_plot),
        "lag_roll_importance_plot": str(out_lag_plot),
        "map_plot": str(out_map) if out_map is not None else None,
    }

    df_eval.to_csv(out_eval, index=False)
    pd.DataFrame([safe_metrics]).to_csv(out_metrics, index=False)
    out_report.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== RUN SUMMARY ===")
    print("Input:", args.input)
    print("Target variable:", target_variable, "| Target column:", target_col)
    print("Resample:", args.resample)
    print("Region:", args.region, "| Mode:", args.mode, "| Horizon(h):", args.horizon)
    print("Target window:", args.target_day, "to", target_day_last, f"({args.target_days} day(s))")
    if args.mode == "strict":
        print("Strict gap tolerance (hours):", args.gap_tol)
    else:
        print("Asof tolerance (hours):", args.asof_tol, "| use_lead_feature:", use_lead)
    print(f"Supervised rows (global): {len(sup)}")
    print(f"Supervised rows (region): {len(sup_region)}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print("XGB params:", get_xgb_params())
    print("Feature count:", len(feature_cols))
    print("Feature list:", feature_cols)
    if "lead_hours_actual" in df_eval.columns:
        print(
            "Lead hours (test) min/median/max:",
            float(np.nanmin(df_eval["lead_hours_actual"])),
            float(np.nanmedian(df_eval["lead_hours_actual"])),
            float(np.nanmax(df_eval["lead_hours_actual"])),
        )
    print("Metrics:", safe_metrics)
    print("Saved:", out_eval)
    print("Saved:", out_metrics)
    print("Saved:", out_plot)
    print("Saved:", out_err_plot)
    print("Saved:", out_feature_csv)
    print("Saved:", out_feature_plot)
    if out_lag_plot.exists():
        print("Saved:", out_lag_plot)
    print("Saved:", out_report)
    if out_map is not None:
        print("Saved map:", out_map)

    return {
        "target_variable": target_variable,
        "target_label": target_label,
        "metrics": safe_metrics,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "report_path": str(out_report),
        "metrics_path": str(out_metrics),
        "plot_path": str(out_plot),
        "error_plot_path": str(out_err_plot),
        "feature_importance_csv": str(out_feature_csv),
        "feature_importance_plot": str(out_feature_plot),
        "lag_roll_importance_plot": str(out_lag_plot) if out_lag_plot.exists() else None,
    }


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    target_variables = ["density", "tec"] if args.target_variable == "both" else [args.target_variable]
    results = [run_training_for_target(args, target_variable=t) for t in target_variables]

    if len(results) > 1:
        target_day_last = (pd.Timestamp(args.target_day) + pd.Timedelta(days=args.target_days - 1)).strftime("%Y-%m-%d")
        target_range_tag = f"{args.target_day}_to_{target_day_last}" if args.target_days > 1 else args.target_day

        summary_rows = []
        for result in results:
            row = {"target_variable": result["target_variable"], "target_label": result["target_label"]}
            row.update(result["metrics"])
            row["feature_count"] = result["feature_count"]
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        out_summary_csv = outdir / f"combined_metrics_summary_{target_range_tag}.csv"
        out_summary_json = outdir / f"combined_metrics_summary_{target_range_tag}.json"
        out_summary_plot = outdir / f"combined_metrics_summary_{target_range_tag}.png"

        summary_df.to_csv(out_summary_csv, index=False)
        out_summary_json.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        save_combined_metrics_plot(results, out_summary_plot)

        print("=== COMBINED SUMMARY ===")
        print("Targets trained:", ", ".join(target_variables))
        print("Saved:", out_summary_csv)
        print("Saved:", out_summary_json)
        print("Saved:", out_summary_plot)


if __name__ == "__main__":
    main()
