from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

import cdflib
import numpy as np
import pandas as pd


SPACE_WEATHER_PATH = Path(".cache_spaceweather") / "Kp_ap_Ap_SN_F107_since_1932.txt"
DNS_BASE = Path("Level2daily_DNS_POD") / "Sat_A"
KMI6_BASE = Path("KMI6")
OUTPUT_BASE = Path("prepared_training_data")

DATE_DIR_RE = re.compile(r"\d{8}$")
KMI6_FILE_RE = re.compile(r"KMI6(?P<doy>\d{3})0\.(?P<yy>\d{2})(?P<kind>o\.gz|n)$", re.IGNORECASE)

LIGHT_SPEED_M_S = 299_792_458.0
GPS_L1_HZ = 1_575_420_000.0
GPS_L2_HZ = 1_227_600_000.0
GPS_L1_WAVELENGTH_M = LIGHT_SPEED_M_S / GPS_L1_HZ
GPS_L2_WAVELENGTH_M = LIGHT_SPEED_M_S / GPS_L2_HZ
CODE_TEC_FACTOR = (
    (GPS_L1_HZ**2 * GPS_L2_HZ**2) / (40.3 * (GPS_L1_HZ**2 - GPS_L2_HZ**2))
) / 1e16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare local training datasets for space-weather, Swarm density, and KMI6 TEC-ready observations."
    )
    parser.add_argument("--start-date", default="2020-01-01", help="Inclusive start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default=None, help="Inclusive end date (YYYY-MM-DD). Defaults to latest local file.")
    parser.add_argument("--output-dir", default=str(OUTPUT_BASE), help="Output directory.")
    parser.add_argument(
        "--density-bin-minutes",
        type=int,
        default=10,
        help="Aggregation window for Swarm density data.",
    )
    parser.add_argument(
        "--tec-sample-seconds",
        type=int,
        default=60,
        help="Sample step for KMI6 observation epochs. Example: 60 keeps one epoch per minute.",
    )
    parser.add_argument(
        "--tec-workers",
        type=int,
        default=1,
        help="Parallel workers for KMI6 daily files.",
    )
    parser.add_argument("--skip-density", action="store_true", help="Skip Swarm density export.")
    parser.add_argument("--skip-tec", action="store_true", help="Skip KMI6 TEC-ready export.")
    return parser.parse_args()


def parse_date(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    return pd.Timestamp(value).normalize()


def date_in_range(value: pd.Timestamp, start_date: pd.Timestamp, end_date: pd.Timestamp | None) -> bool:
    if value < start_date:
        return False
    if end_date is not None and value > end_date:
        return False
    return True


def summarize_dates(dates: list[pd.Timestamp]) -> dict[str, Any]:
    if not dates:
        return {
            "count": 0,
            "first_date": None,
            "last_date": None,
            "missing_days": 0,
            "missing_examples": [],
        }

    ordered = sorted(pd.Timestamp(d).normalize() for d in dates)
    full_range = pd.date_range(ordered[0], ordered[-1], freq="D")
    missing = sorted(set(full_range) - set(ordered))
    return {
        "count": len(ordered),
        "first_date": ordered[0].date().isoformat(),
        "last_date": ordered[-1].date().isoformat(),
        "missing_days": len(missing),
        "missing_examples": [ts.date().isoformat() for ts in missing[:10]],
    }


def build_inventory() -> dict[str, Any]:
    inventory: dict[str, Any] = {
        "space_weather_file": {"path": str(SPACE_WEATHER_PATH), "exists": SPACE_WEATHER_PATH.exists()},
        "dns_density": summarize_dates(list_density_dates()),
        "kmi6_obs": summarize_dates(list_kmi6_dates(kind="o.gz")),
        "kmi6_nav": summarize_dates(list_kmi6_dates(kind="n")),
    }

    if SPACE_WEATHER_PATH.exists():
        daily = load_space_weather_daily(SPACE_WEATHER_PATH)
        inventory["space_weather_file"].update(
            {
                "rows": int(len(daily)),
                "first_date": daily["date_utc"].min().date().isoformat(),
                "last_date": daily["date_utc"].max().date().isoformat(),
            }
        )

    return inventory


def list_density_dates() -> list[pd.Timestamp]:
    dates: list[pd.Timestamp] = []
    if not DNS_BASE.exists():
        return dates

    for path in DNS_BASE.iterdir():
        if path.is_dir() and DATE_DIR_RE.fullmatch(path.name):
            dates.append(pd.Timestamp(path.name))
    return sorted(dates)


def list_kmi6_dates(kind: str) -> list[pd.Timestamp]:
    dates: list[pd.Timestamp] = []
    if not KMI6_BASE.exists():
        return dates

    for year_dir in sorted(p for p in KMI6_BASE.iterdir() if p.is_dir()):
        for file_path in year_dir.iterdir():
            match = KMI6_FILE_RE.fullmatch(file_path.name)
            if not match or match.group("kind").lower() != kind.lower():
                continue
            year = 2000 + int(match.group("yy"))
            doy = int(match.group("doy"))
            date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)
            dates.append(date.normalize())
    return sorted(dates)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_dataframe(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        frame.to_csv(path, index=False, compression="gzip")
    else:
        frame.to_csv(path, index=False)


def add_utc_time_features(frame: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    ts = pd.to_datetime(frame[timestamp_col], utc=True)
    frame = frame.copy()
    frame["year"] = ts.dt.year
    frame["month"] = ts.dt.month
    frame["day"] = ts.dt.day
    frame["day_of_year"] = ts.dt.dayofyear
    frame["hour_utc"] = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    frame["day_of_year_sin"] = np.sin(2.0 * np.pi * (frame["day_of_year"] - 1) / 366.0)
    frame["day_of_year_cos"] = np.cos(2.0 * np.pi * (frame["day_of_year"] - 1) / 366.0)
    frame["hour_utc_sin"] = np.sin(2.0 * np.pi * frame["hour_utc"] / 24.0)
    frame["hour_utc_cos"] = np.cos(2.0 * np.pi * frame["hour_utc"] / 24.0)
    return frame


def add_fixed_offset_hour_features(
    frame: pd.DataFrame,
    timestamp_col: str,
    offset_hours: int,
    prefix: str,
) -> pd.DataFrame:
    ts = pd.to_datetime(frame[timestamp_col], utc=True) + pd.to_timedelta(offset_hours, unit="h")
    hours = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    frame = frame.copy()
    frame[f"{prefix}_hour"] = hours
    frame[f"{prefix}_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    frame[f"{prefix}_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    return frame


def add_hour_cyclical_features(frame: pd.DataFrame, source_col: str, prefix: str) -> pd.DataFrame:
    angle = 2.0 * np.pi * frame[source_col] / 24.0
    frame = frame.copy()
    frame[f"{prefix}_sin"] = np.sin(angle)
    frame[f"{prefix}_cos"] = np.cos(angle)
    return frame


def merge_space_weather_features(frame: pd.DataFrame, space_weather_3h: pd.DataFrame) -> pd.DataFrame:
    left = frame.sort_values("timestamp_utc").reset_index(drop=True)
    right = space_weather_3h.sort_values("timestamp_utc").reset_index(drop=True)
    merged = pd.merge_asof(left, right, on="timestamp_utc", direction="backward")
    return merged


def load_space_weather_daily(file_path: Path) -> pd.DataFrame:
    columns = [
        "year",
        "month",
        "day",
        "days_since_1932",
        "days_midday_since_1932",
        "bartels_rotation",
        "bartels_day",
        "kp_1",
        "kp_2",
        "kp_3",
        "kp_4",
        "kp_5",
        "kp_6",
        "kp_7",
        "kp_8",
        "ap_1",
        "ap_2",
        "ap_3",
        "ap_4",
        "ap_5",
        "ap_6",
        "ap_7",
        "ap_8",
        "ap_daily",
        "sunspot_number",
        "f107obs",
        "f107adj",
        "definitive_flag",
    ]

    daily = pd.read_csv(
        file_path,
        comment="#",
        sep=r"\s+",
        names=columns,
        engine="python",
    )
    daily["date_utc"] = pd.to_datetime(daily[["year", "month", "day"]], utc=True)
    daily = daily.sort_values("date_utc").reset_index(drop=True)

    for column in [col for col in daily.columns if col.startswith("kp_")]:
        daily[column] = daily[column].replace(-1.0, np.nan)
    for column in [col for col in daily.columns if col.startswith("ap_")] + ["sunspot_number"]:
        daily[column] = daily[column].replace(-1, np.nan)
    for column in ["f107obs", "f107adj"]:
        daily[column] = daily[column].replace(-1.0, np.nan)

    daily["f107obs_27d_mean"] = daily["f107obs"].rolling(27, min_periods=1).mean()
    daily["f107obs_81d_mean"] = daily["f107obs"].rolling(81, min_periods=1).mean()
    daily["ap_daily_7d_mean"] = daily["ap_daily"].rolling(7, min_periods=1).mean()
    daily["sunspot_27d_mean"] = daily["sunspot_number"].rolling(27, min_periods=1).mean()
    return daily


def build_space_weather_exports(
    file_path: Path,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = load_space_weather_daily(file_path)
    daily_dates = daily["date_utc"].dt.tz_localize(None)
    if end_date is not None:
        daily = daily[(daily_dates >= start_date) & (daily_dates <= end_date)]
    else:
        daily = daily[daily_dates >= start_date]

    interval_frames: list[pd.DataFrame] = []
    for index in range(1, 9):
        frame = daily[
            [
                "date_utc",
                "ap_daily",
                "ap_daily_7d_mean",
                "sunspot_number",
                "sunspot_27d_mean",
                "f107obs",
                "f107adj",
                "f107obs_27d_mean",
                "f107obs_81d_mean",
                "definitive_flag",
            ]
        ].copy()
        frame["timestamp_utc"] = frame["date_utc"] + pd.to_timedelta((index - 1) * 3, unit="h")
        frame["kp_3h"] = daily[f"kp_{index}"].values
        frame["ap_3h"] = daily[f"ap_{index}"].values
        frame["three_hour_slot"] = index
        interval_frames.append(frame)

    interval = pd.concat(interval_frames, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    interval["kp_prev_3h"] = interval["kp_3h"].shift(1)
    interval["ap_prev_3h"] = interval["ap_3h"].shift(1)
    interval["kp_24h_mean"] = interval["kp_3h"].rolling(8, min_periods=1).mean()
    interval["ap_24h_mean"] = interval["ap_3h"].rolling(8, min_periods=1).mean()
    interval["kp_48h_mean"] = interval["kp_3h"].rolling(16, min_periods=1).mean()
    interval["ap_48h_mean"] = interval["ap_3h"].rolling(16, min_periods=1).mean()
    interval["storm_kp_ge_5"] = (interval["kp_3h"] >= 5.0).astype("Int64")
    interval = add_utc_time_features(interval, "timestamp_utc")
    interval = interval.rename(
        columns={
            "date_utc": "space_weather_day_start_utc",
            "year": "space_weather_year",
            "month": "space_weather_month",
            "day": "space_weather_day",
            "day_of_year": "space_weather_day_of_year",
            "hour_utc": "space_weather_interval_hour_utc",
            "day_of_year_sin": "space_weather_day_of_year_sin",
            "day_of_year_cos": "space_weather_day_of_year_cos",
            "hour_utc_sin": "space_weather_interval_hour_utc_sin",
            "hour_utc_cos": "space_weather_interval_hour_utc_cos",
        }
    )
    return daily, interval


def list_dns_files(start_date: pd.Timestamp, end_date: pd.Timestamp | None) -> list[Path]:
    files: list[Path] = []
    if not DNS_BASE.exists():
        return files

    for day_dir in sorted(DNS_BASE.iterdir()):
        if not day_dir.is_dir() or not DATE_DIR_RE.fullmatch(day_dir.name):
            continue
        date = pd.Timestamp(day_dir.name)
        if not date_in_range(date, start_date, end_date):
            continue
        cdf_files = sorted(day_dir.glob("*.cdf"))
        if cdf_files:
            files.append(cdf_files[0])
    return files


def read_cdf_epoch_as_utc(values: np.ndarray) -> pd.Series:
    return pd.to_datetime(cdflib.cdfepoch.to_datetime(values), utc=True)


def clean_fill_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    array[np.abs(array) > 1.0e20] = np.nan
    return array


def load_density_day(cdf_path: Path, bin_minutes: int) -> pd.DataFrame:
    cdf = cdflib.CDF(str(cdf_path))
    frame = pd.DataFrame(
        {
            "timestamp_utc": read_cdf_epoch_as_utc(cdf.varget("time")),
            "density": clean_fill_values(cdf.varget("density")),
            "density_orbitmean": clean_fill_values(cdf.varget("density_orbitmean")),
            "altitude_m": clean_fill_values(cdf.varget("altitude")),
            "latitude_deg": clean_fill_values(cdf.varget("latitude")),
            "longitude_deg": clean_fill_values(cdf.varget("longitude")),
            "local_solar_time_hours": clean_fill_values(cdf.varget("local_solar_time")),
            "validity_flag": np.asarray(cdf.varget("validity_flag"), dtype=float),
        }
    )
    frame["validity_flag_good"] = (frame["validity_flag"] == 0.0).astype(float)
    frame["local_solar_time_sin_raw"] = np.sin(2.0 * np.pi * frame["local_solar_time_hours"] / 24.0)
    frame["local_solar_time_cos_raw"] = np.cos(2.0 * np.pi * frame["local_solar_time_hours"] / 24.0)

    freq = f"{bin_minutes}min"
    aggregated = (
        frame.set_index("timestamp_utc")
        .resample(freq)
        .agg(
            density_mean=("density", "mean"),
            density_median=("density", "median"),
            density_std=("density", "std"),
            density_count=("density", "count"),
            density_orbitmean_mean=("density_orbitmean", "mean"),
            altitude_m_mean=("altitude_m", "mean"),
            latitude_deg_mean=("latitude_deg", "mean"),
            longitude_deg_mean=("longitude_deg", "mean"),
            local_solar_time_sin_mean=("local_solar_time_sin_raw", "mean"),
            local_solar_time_cos_mean=("local_solar_time_cos_raw", "mean"),
            validity_flag_good_fraction=("validity_flag_good", "mean"),
        )
        .reset_index()
    )

    angle = np.arctan2(
        aggregated["local_solar_time_sin_mean"],
        aggregated["local_solar_time_cos_mean"],
    )
    aggregated["local_solar_time_hours"] = np.mod(angle, 2.0 * np.pi) * 24.0 / (2.0 * np.pi)
    aggregated["density_ratio_to_orbitmean"] = (
        aggregated["density_mean"] / aggregated["density_orbitmean_mean"]
    )
    aggregated["log10_density_mean"] = np.log10(aggregated["density_mean"].where(aggregated["density_mean"] > 0))
    aggregated = add_utc_time_features(aggregated, "timestamp_utc")
    aggregated = add_hour_cyclical_features(aggregated, "local_solar_time_hours", "local_solar_time")
    aggregated["source_date"] = pd.Timestamp(cdf_path.parent.name).date().isoformat()
    return aggregated


def build_density_exports(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp | None,
    bin_minutes: int,
    space_weather_3h: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for cdf_path in list_dns_files(start_date, end_date):
        frames.append(load_density_day(cdf_path, bin_minutes))

    if not frames:
        density = pd.DataFrame(columns=["timestamp_utc"])
        return density, density.copy()

    density = pd.concat(frames, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    training = merge_space_weather_features(density, space_weather_3h)
    return density, training


def open_text_maybe_gzip(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", errors="ignore")
    return path.open(mode="r", encoding="utf-8", errors="ignore")


def parse_rinex_header(stream) -> dict[str, Any]:
    header: dict[str, Any] = {
        "obs_types": [],
        "obs_type_count": 0,
        "approx_position_xyz": None,
        "interval_seconds": None,
        "marker_name": None,
    }

    while True:
        line = stream.readline()
        if not line:
            raise ValueError("Unexpected EOF while reading RINEX header.")
        padded = line.rstrip("\n").ljust(80)
        value = padded[:60]
        label = padded[60:].strip()

        if label == "# / TYPES OF OBSERV":
            parts = value.split()
            if not header["obs_types"]:
                header["obs_type_count"] = int(parts[0])
                header["obs_types"].extend(parts[1:])
            else:
                header["obs_types"].extend(parts)
            header["obs_types"] = header["obs_types"][: header["obs_type_count"]]
        elif label == "APPROX POSITION XYZ":
            coords = value.split()
            if len(coords) >= 3:
                header["approx_position_xyz"] = tuple(float(coord) for coord in coords[:3])
        elif label == "INTERVAL":
            interval = value.split()
            if interval:
                header["interval_seconds"] = float(interval[0])
        elif label == "MARKER NAME":
            header["marker_name"] = value.strip()
        elif label == "END OF HEADER":
            return header


def parse_satellite_ids(text: str) -> list[str]:
    ids: list[str] = []
    usable = text.rstrip("\n")
    for start in range(0, len(usable), 3):
        token = usable[start : start + 3].strip()
        if token:
            ids.append(token)
    return ids


def parse_rinex_float(value: str) -> float:
    text = value.strip()
    if not text:
        return math.nan
    try:
        return float(text.replace("D", "E"))
    except ValueError:
        return math.nan


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    a = 6_378_137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    b = a * (1.0 - f)
    ep2 = (a**2 - b**2) / b**2

    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    theta = math.atan2(z * a, p * b)
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)

    lat = math.atan2(
        z + ep2 * b * sin_theta**3,
        p - e2 * a * cos_theta**3,
    )
    sin_lat = math.sin(lat)
    n = a / math.sqrt(1.0 - e2 * sin_lat**2)
    alt = p / math.cos(lat) - n

    return math.degrees(lat), math.degrees(lon), alt


def list_kmi6_obs_files(start_date: pd.Timestamp, end_date: pd.Timestamp | None) -> list[tuple[pd.Timestamp, Path]]:
    files: list[tuple[pd.Timestamp, Path]] = []
    if not KMI6_BASE.exists():
        return files

    for year_dir in sorted(p for p in KMI6_BASE.iterdir() if p.is_dir()):
        for file_path in sorted(year_dir.iterdir()):
            match = KMI6_FILE_RE.fullmatch(file_path.name)
            if not match or match.group("kind").lower() != "o.gz":
                continue

            year = 2000 + int(match.group("yy"))
            doy = int(match.group("doy"))
            date = (pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)).normalize()
            if date_in_range(date, start_date, end_date):
                files.append((date, file_path))
    return files


def build_timestamp_utc(year: int, month: int, day: int, hour: int, minute: int, second_float: float) -> pd.Timestamp:
    base = pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute, tz="UTC")
    milliseconds = int(round(second_float * 1000.0))
    return base + pd.to_timedelta(milliseconds, unit="ms")


def extract_kmi6_tec_day(obs_path: Path, sample_seconds: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open_text_maybe_gzip(obs_path) as stream:
        header = parse_rinex_header(stream)
        obs_types = header["obs_types"]
        obs_line_count = math.ceil(len(obs_types) / 5)

        while True:
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue

            parts = line[:32].split()
            if len(parts) < 8:
                continue

            year = int(parts[0])
            year += 2000 if year < 80 else 1900
            month = int(parts[1])
            day = int(parts[2])
            hour = int(parts[3])
            minute = int(parts[4])
            second_float = float(parts[5])
            event_flag = int(parts[6])
            count = int(parts[7])

            if event_flag > 1:
                for _ in range(count):
                    stream.readline()
                continue

            timestamp_utc = build_timestamp_utc(year, month, day, hour, minute, second_float)
            seconds_of_day = int((timestamp_utc - timestamp_utc.normalize()).total_seconds())
            selected = seconds_of_day % sample_seconds == 0

            satellite_ids = parse_satellite_ids(line[32:])
            while len(satellite_ids) < count:
                continuation = stream.readline()
                if not continuation:
                    break
                satellite_ids.extend(parse_satellite_ids(continuation[32:] if len(continuation) > 32 else continuation))

            if not selected:
                for _ in satellite_ids:
                    for _ in range(obs_line_count):
                        stream.readline()
                continue

            code_stec_values: list[float] = []
            phase_gf_values: list[float] = []
            s1_values: list[float] = []
            s2_values: list[float] = []
            gps_sat_count = 0

            for sat_id in satellite_ids:
                obs_lines = [(stream.readline().rstrip("\n")).ljust(80) for _ in range(obs_line_count)]
                raw = "".join(obs_lines)

                if not sat_id.startswith("G"):
                    continue

                gps_sat_count += 1
                values = [
                    parse_rinex_float(raw[index * 16 : index * 16 + 14])
                    for index in range(len(obs_types))
                ]
                observation_map = dict(zip(obs_types, values))

                c1 = observation_map.get("C1", math.nan)
                p2 = observation_map.get("P2", math.nan)
                l1 = observation_map.get("L1", math.nan)
                l2 = observation_map.get("L2", math.nan)
                s1 = observation_map.get("S1", math.nan)
                s2 = observation_map.get("S2", math.nan)

                if not math.isnan(c1) and not math.isnan(p2):
                    code_stec_values.append(CODE_TEC_FACTOR * (p2 - c1))
                if not math.isnan(l1) and not math.isnan(l2):
                    phase_gf_values.append((l1 * GPS_L1_WAVELENGTH_M) - (l2 * GPS_L2_WAVELENGTH_M))
                if not math.isnan(s1):
                    s1_values.append(s1)
                if not math.isnan(s2):
                    s2_values.append(s2)

            records.append(
                {
                    "timestamp_utc": timestamp_utc,
                    "station": header.get("marker_name") or "KMI6",
                    "sample_step_seconds": sample_seconds,
                    "gps_sat_count": gps_sat_count,
                    "gps_sat_count_code_stec": len(code_stec_values),
                    "gps_sat_count_phase_gf": len(phase_gf_values),
                    "code_stec_tecu_mean": float(np.mean(code_stec_values)) if code_stec_values else math.nan,
                    "code_stec_tecu_median": float(np.median(code_stec_values)) if code_stec_values else math.nan,
                    "code_stec_tecu_std": float(np.std(code_stec_values)) if code_stec_values else math.nan,
                    "phase_geometry_free_m_mean": float(np.mean(phase_gf_values)) if phase_gf_values else math.nan,
                    "phase_geometry_free_m_median": float(np.median(phase_gf_values)) if phase_gf_values else math.nan,
                    "signal_s1_mean": float(np.mean(s1_values)) if s1_values else math.nan,
                    "signal_s2_mean": float(np.mean(s2_values)) if s2_values else math.nan,
                    "source_file": obs_path.name,
                }
            )

    meta = {
        "marker_name": header.get("marker_name"),
        "interval_seconds": header.get("interval_seconds"),
        "approx_position_xyz": header.get("approx_position_xyz"),
    }
    return pd.DataFrame(records), meta


def extract_kmi6_tec_day_worker(args: tuple[str, int]) -> tuple[pd.DataFrame, dict[str, Any]]:
    obs_path_str, sample_seconds = args
    return extract_kmi6_tec_day(Path(obs_path_str), sample_seconds)


def build_kmi6_exports(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp | None,
    sample_seconds: int,
    space_weather_3h: pd.DataFrame,
    tec_workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    metadata: dict[str, Any] = {"station": "KMI6"}

    obs_files = list_kmi6_obs_files(start_date, end_date)
    if tec_workers > 1 and len(obs_files) > 1:
        work_items = [(str(obs_path), sample_seconds) for _, obs_path in obs_files]
        with concurrent.futures.ThreadPoolExecutor(max_workers=tec_workers) as executor:
            for frame, meta in executor.map(extract_kmi6_tec_day_worker, work_items):
                if not frame.empty:
                    frames.append(frame)
                if meta.get("approx_position_xyz") and "approx_position_xyz" not in metadata:
                    metadata.update(meta)
    else:
        for _, obs_path in obs_files:
            frame, meta = extract_kmi6_tec_day(obs_path, sample_seconds)
            if not frame.empty:
                frames.append(frame)
            if meta.get("approx_position_xyz") and "approx_position_xyz" not in metadata:
                metadata.update(meta)

    if not frames:
        tec = pd.DataFrame(columns=["timestamp_utc"])
        return tec, tec.copy(), metadata

    tec = pd.concat(frames, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    tec = add_utc_time_features(tec, "timestamp_utc")
    tec = add_fixed_offset_hour_features(tec, "timestamp_utc", 7, "bangkok_local")

    if metadata.get("approx_position_xyz"):
        x, y, z = metadata["approx_position_xyz"]
        lat, lon, alt = ecef_to_geodetic(x, y, z)
        tec["station_latitude_deg"] = lat
        tec["station_longitude_deg"] = lon
        tec["station_altitude_m"] = alt
        metadata["station_latitude_deg"] = lat
        metadata["station_longitude_deg"] = lon
        metadata["station_altitude_m"] = alt

    training = merge_space_weather_features(tec, space_weather_3h)
    return tec, training, metadata


def main() -> None:
    args = parse_args()
    start_date = parse_date(args.start_date)
    end_date = parse_date(args.end_date)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()
    save_json(inventory, output_dir / "source_inventory.json")

    if not SPACE_WEATHER_PATH.exists():
        raise FileNotFoundError(f"Missing space-weather cache: {SPACE_WEATHER_PATH}")

    space_weather_daily, space_weather_3h = build_space_weather_exports(
        SPACE_WEATHER_PATH,
        start_date=start_date,
        end_date=end_date,
    )
    save_dataframe(space_weather_daily, output_dir / "space_weather_daily.csv")
    save_dataframe(space_weather_3h, output_dir / "space_weather_3h.csv")

    if not args.skip_density:
        density, density_training = build_density_exports(
            start_date=start_date,
            end_date=end_date,
            bin_minutes=args.density_bin_minutes,
            space_weather_3h=space_weather_3h,
        )
        density_suffix = f"{args.density_bin_minutes}min"
        save_dataframe(density, output_dir / f"swarm_density_{density_suffix}.csv")
        save_dataframe(density_training, output_dir / f"swarm_density_training_{density_suffix}.csv")

    if not args.skip_tec:
        tec_start = max(start_date, pd.Timestamp("2024-01-01"))
        tec, tec_training, tec_metadata = build_kmi6_exports(
            start_date=tec_start,
            end_date=end_date,
            sample_seconds=args.tec_sample_seconds,
            space_weather_3h=space_weather_3h,
            tec_workers=args.tec_workers,
        )
        tec_suffix = f"{args.tec_sample_seconds}s"
        save_dataframe(tec, output_dir / f"kmi6_tec_{tec_suffix}.csv.gz")
        save_dataframe(tec_training, output_dir / f"kmi6_tec_training_{tec_suffix}.csv.gz")
        save_json(tec_metadata, output_dir / "kmi6_station_metadata.json")

    summary = {
        "requested_start_date": start_date.date().isoformat(),
        "requested_end_date": end_date.date().isoformat() if end_date is not None else None,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
    }
    save_json(summary, output_dir / "export_summary.json")


if __name__ == "__main__":
    main()
