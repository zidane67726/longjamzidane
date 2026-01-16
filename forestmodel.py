"""
Electricity Theft / Fraud / Faulty Meter / TLID Loss Detection (Train -> Live)
=============================================================================
Fixes included:
1) Timestamp parsing FIXED for your datasets (DD-MM-YYYY HH:MM).
2) Source 'kwh' is treated as source_kwh automatically.
3) TLID loss is computed every live bin, and LINE_TAPPING_ALERT triggers on streak.

Outputs (OUT_DIR):
- realtime_meter_scores.csv
- realtime_alerts.csv
- realtime_tlid_loss.csv
- detection_summary.txt
- tlid_debug.txt
"""

import os
import time
import warnings
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, RobustScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ===================== PATHS (EDIT THESE) =====================
CONSUMER_CSV = r"D:\newproject\weekly_multi_meter_dataset_anomalies_last2days-2.csv"
SOURCE_CSV   = r"D:\newproject\transformer_supply_highloss_30plus.csv"
OUT_DIR      = r"D:\newproject\out"
FREQ         = "15min"

# ===================== OPTIONAL RENAMES =====================
CONSUMER_RENAME = {"TLID": "tlid", "power_fac": "pf", "power_kw": "powerkw"}
SOURCE_RENAME = {
    "TLID": "tlid",
    "sourcekwh": "source_kwh",
    "source_kwh": "source_kwh",
    "kwh": "source_kwh",
    "energy": "source_kwh",
}

# ===================== OUTPUT FILES =====================
ALERTS_FILE = "realtime_alerts.csv"
METER_SCORES_FILE = "realtime_meter_scores.csv"
TLID_LOSS_FILE = "realtime_tlid_loss.csv"
SUMMARY_FILE = "detection_summary.txt"
TLID_DEBUG_FILE = "tlid_debug.txt"

# ===================== FEATURES =====================
CANDIDATE_FEATURES = ["kwh", "voltage", "current", "pf", "powerkw"]
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]


# ===================== CONFIG =====================
@dataclass
class Config:
    train_days: int = 5
    live_days: int = 2
    history_days: int = 5

    # ML
    min_points_to_train: int = 96
    contamination_meter: float = 0.01
    iforest_trees: int = 150
    use_robust_scaler: bool = True

    # Basic thresholds
    near_zero_kwh: float = 0.01
    pf_low: float = 0.75
    voltage_low: float = 180
    voltage_high: float = 260

    # Stuck detection
    stuck_window_points: int = 12
    stuck_eps: float = 1e-6
    stuck_std_threshold: float = 0.001

    # ZERO meter detection
    zero_meter_kwh_th: float = 0.05
    zero_meter_bins: int = 12
    zero_meter_min_voltage: float = 150.0

    # Bypass ratio
    tapping_ratio_th: float = 0.05
    tapping_min_current: float = 0.3
    tapping_min_kwh: float = 0.0

    # TLID loss
    tech_loss_baseline: float = 0.40
    max_reasonable_loss: float = 0.90
    min_source_kwh: float = 0.1
    tlid_alert_persist_n: int = 2

    # Alert persistence
    meter_alert_persist_n: int = 3
    high_risk_threshold: int = 60

    # Terminal
    live_print_enabled: bool = True
    live_print_every_bins: int = 1


config = Config()


@dataclass
class MeterModel:
    scaler: Any
    model: IsolationForest
    features: List[str]
    train_samples: int
    train_time: pd.Timestamp


@dataclass
class Statistics:
    live_bins_processed: int = 0
    total_meters_scored: int = 0
    total_anomalies: int = 0
    total_alerts: int = 0
    meter_alerts: int = 0
    tlid_alerts: int = 0
    models_trained: int = 0
    tlid_rows_written: int = 0


# ===================== HELPERS =====================
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def safe_remove(path: str) -> str:
    if not os.path.exists(path):
        return path
    try:
        os.remove(path)
        return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        return f"{base}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}{ext}"

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip().lower() for c in df.columns]
    return df

def normalize_id(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = " ".join(s.split())
    return s.upper()

def floor_to_bin(ts: pd.Series, freq: str = FREQ) -> pd.Series:
    return ts.dt.floor(freq)

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hour = df["timestamp"].dt.hour.to_numpy()
    dow = df["timestamp"].dt.dayofweek.to_numpy()
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return df

def append_csv(path: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)

def read_table_robust(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, engine="python", on_bad_lines="skip")

def force_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def parse_timestamp_series_fixed(ts: pd.Series) -> pd.Series:
    """
    FIXED for your dataset format: DD-MM-YYYY HH:MM
    Example: 06-01-2026 12:15  (Jan 6, 2026)
    """
    s = ts.astype(str).str.strip()

    # Try exact format first (fast + correct)
    dt = pd.to_datetime(s, format="%d-%m-%Y %H:%M", errors="coerce")
    ok = dt.notna().mean()

    if ok >= 0.95:
        return dt

    # Fallback: sometimes seconds exist
    dt2 = pd.to_datetime(s, format="%d-%m-%Y %H:%M:%S", errors="coerce")
    if dt2.notna().mean() > ok:
        dt = dt2
        ok = dt.notna().mean()

    # Final fallback: dayfirst parser
    if ok < 0.95:
        dt3 = pd.to_datetime(s, errors="coerce", dayfirst=True)
        if dt3.notna().mean() > ok:
            dt = dt3

    return dt


# ===================== LOADERS =====================
def load_consumer(path: str) -> pd.DataFrame:
    df = read_table_robust(path)
    logger.info(f"Loaded consumer: {len(df)} rows")

    df = normalize_columns(df)
    df = df.rename(columns={k.lower(): v for k, v in CONSUMER_RENAME.items()})

    required = {"timestamp", "meter_id", "tlid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[CONSUMER] Missing columns: {missing}. Found: {df.columns.tolist()}")

    df["timestamp"] = parse_timestamp_series_fixed(df["timestamp"])
    df["meter_id"] = df["meter_id"].astype(str).str.strip()
    df["tlid"] = df["tlid"].apply(normalize_id)
    df = df.dropna(subset=["timestamp", "meter_id"])
    df = df[df["tlid"] != ""]

    if "kwh" not in df.columns:
        if "energy" in df.columns:
            df["kwh"] = df["energy"]
        else:
            raise ValueError("[CONSUMER] Need 'kwh' (or 'energy')")

    df = force_numeric(df, ["kwh", "voltage", "current", "pf", "powerkw"])
    df.loc[df["kwh"] < 0, "kwh"] = np.nan
    df = df.dropna(subset=["kwh"])

    df["tbin"] = floor_to_bin(df["timestamp"])
    df = df.sort_values(["tbin", "meter_id", "timestamp"]).drop_duplicates(["tbin", "meter_id"], keep="last")
    df = add_time_features(df)

    logger.info(f"[CONSUMER] tbins: {df['tbin'].min()} -> {df['tbin'].max()}  count={df['tbin'].nunique()}")
    logger.info(f"[CONSUMER] meters: {df['meter_id'].nunique()}  tlids: {df['tlid'].nunique()}")
    return df.sort_values(["tbin", "meter_id"]).reset_index(drop=True)

def load_source(path: str) -> pd.DataFrame:
    df = read_table_robust(path)
    logger.info(f"Loaded source: {len(df)} rows")

    if df.empty:
        return df

    df = normalize_columns(df)
    df = df.rename(columns={k.lower(): v for k, v in SOURCE_RENAME.items()})

    required = {"timestamp", "tlid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[SOURCE] Missing columns: {missing}. Found: {df.columns.tolist()}")

    df["timestamp"] = parse_timestamp_series_fixed(df["timestamp"])
    df["tlid"] = df["tlid"].apply(normalize_id)
    df = df.dropna(subset=["timestamp"])
    df = df[df["tlid"] != ""]

    if "source_kwh" not in df.columns:
        raise ValueError("[SOURCE] Need 'source_kwh' or 'kwh' mapped via SOURCE_RENAME")

    df = force_numeric(df, ["source_kwh"])
    df.loc[df["source_kwh"] < 0, "source_kwh"] = np.nan
    df = df.dropna(subset=["source_kwh"])

    df["tbin"] = floor_to_bin(df["timestamp"])
    df = df.sort_values(["tbin", "tlid", "timestamp"]).drop_duplicates(["tbin", "tlid"], keep="last")

    logger.info(f"[SOURCE] tbins: {df['tbin'].min()} -> {df['tbin'].max()}  count={df['tbin'].nunique()}")
    logger.info(f"[SOURCE] tlids: {df['tlid'].nunique()}")
    return df.sort_values(["tbin", "tlid"]).reset_index(drop=True)


# ===================== MODEL =====================
def train_meter_model(df_hist: pd.DataFrame) -> Optional[MeterModel]:
    if df_hist is None or df_hist.empty:
        return None

    feats = [c for c in CANDIDATE_FEATURES if c in df_hist.columns and df_hist[c].notna().any()] + TIME_FEATURES
    if "kwh" not in feats:
        return None

    df_hist = force_numeric(df_hist, feats)
    df_clean = df_hist.dropna(subset=feats)
    if len(df_clean) < config.min_points_to_train:
        return None

    X = df_clean[feats].to_numpy(dtype=float, copy=False)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) < config.min_points_to_train:
        return None

    scaler = RobustScaler() if config.use_robust_scaler else StandardScaler()
    Xs = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=config.iforest_trees,
        contamination=config.contamination_meter,
        max_samples="auto",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(Xs)

    return MeterModel(scaler=scaler, model=model, features=feats, train_samples=int(len(X)), train_time=pd.Timestamp.now())

def score_row(row: pd.Series, mm: Optional[MeterModel]) -> Tuple[float, int]:
    if mm is None:
        return np.nan, 0
    r = row.to_frame().T.copy()
    for c in mm.features:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    if r[mm.features].isna().any(axis=1).iloc[0]:
        return np.nan, 0
    X = r[mm.features].to_numpy(dtype=float, copy=False)
    if not np.isfinite(X).all():
        return np.nan, 0
    Xs = mm.scaler.transform(X)
    pred = mm.model.predict(Xs)[0]
    score = mm.model.decision_function(Xs)[0]
    return float(score), int(pred == -1)


# ===================== RULES =====================
def stuck_flag(hist: pd.DataFrame) -> int:
    if hist is None or len(hist) < config.stuck_window_points + 1:
        return 0
    d = hist.sort_values("timestamp")["kwh"].tail(config.stuck_window_points + 1)
    diffs = d.diff().abs().iloc[1:]
    if diffs.isna().any():
        return 0
    return int((diffs.max() <= config.stuck_eps) and (diffs.std() <= config.stuck_std_threshold))

def zero_meter_flag(hist: pd.DataFrame) -> int:
    if hist is None or hist.empty:
        return 0
    h = hist.sort_values("timestamp").tail(config.zero_meter_bins)
    if len(h) < config.zero_meter_bins:
        return 0
    k = pd.to_numeric(h["kwh"], errors="coerce")
    if k.isna().any():
        return 0
    if not (k <= config.zero_meter_kwh_th).all():
        return 0
    if "voltage" in h.columns:
        v = pd.to_numeric(h["voltage"], errors="coerce").dropna()
        if len(v) > 0 and v.mean() < config.zero_meter_min_voltage:
            return 0
    return 1

def rule_flags(r: pd.Series, stuck: int, zero_m: int) -> Dict[str, int]:
    flags = {
        "bypass": 0,
        "low_pf": 0,
        "bad_voltage": 0,
        "stuck": int(stuck),
        "zero_consumption": 0,
        "zero_meter": int(zero_m),
    }

    pf = r.get("pf", np.nan)
    if pd.notna(pf) and pf < config.pf_low:
        flags["low_pf"] = 1

    v = r.get("voltage", np.nan)
    if pd.notna(v) and (v < config.voltage_low or v > config.voltage_high):
        flags["bad_voltage"] = 1

    kwh = r.get("kwh", np.nan)
    cur = r.get("current", np.nan)
    if pd.notna(kwh) and kwh <= config.near_zero_kwh:
        flags["zero_consumption"] = 1

    if pd.notna(kwh) and pd.notna(cur) and cur >= config.tapping_min_current:
        ratio = kwh / (cur + 1e-9)
        if ratio <= config.tapping_ratio_th and kwh >= config.tapping_min_kwh:
            flags["bypass"] = 1

    return flags

def risk_score(anom: int, flags: Dict[str, int]) -> int:
    score = 0
    if anom == 1:
        score += 30
    score += flags.get("bypass", 0) * 45
    score += flags.get("stuck", 0) * 25
    score += flags.get("zero_meter", 0) * 35
    score += flags.get("bad_voltage", 0) * 10
    score += flags.get("low_pf", 0) * 10
    score += flags.get("zero_consumption", 0) * 5
    return int(min(100, score))


# ===================== TLID LOSS =====================
def tlid_balance_for_bin(cons_bin: pd.DataFrame, src_bin: pd.DataFrame) -> pd.DataFrame:
    if src_bin is None or src_bin.empty:
        return pd.DataFrame()

    s = src_bin.groupby("tlid", as_index=False).agg(source_kwh=("source_kwh", "sum"))

    if cons_bin is None or cons_bin.empty:
        c = pd.DataFrame({"tlid": [], "cons_kwh": [], "meter_count": []})
    else:
        c = cons_bin.groupby("tlid", as_index=False).agg(cons_kwh=("kwh", "sum"), meter_count=("meter_id", "nunique"))

    m = s.merge(c, on="tlid", how="left")
    m["cons_kwh"] = m["cons_kwh"].fillna(0.0)
    m["meter_count"] = m["meter_count"].fillna(0).astype(int)

    m["loss_kwh"] = m["source_kwh"] - m["cons_kwh"]
    m["loss_ratio"] = np.where(
        m["source_kwh"] > config.min_source_kwh,
        m["loss_kwh"] / m["source_kwh"],
        np.nan
    )

    m["is_suspicious"] = (
        m["loss_ratio"].notna()
        & (m["loss_ratio"] > config.tech_loss_baseline)
        & (m["loss_ratio"] < config.max_reasonable_loss)
    ).astype(int)

    return m


def save_summary(stats: Statistics, output_path: str) -> None:
    txt = (
        f"{'='*60}\n"
        f"DETECTION SUMMARY\n"
        f"{'='*60}\n"
        f"Live bins processed: {stats.live_bins_processed}\n"
        f"Meters scored: {stats.total_meters_scored}\n"
        f"ML anomalies: {stats.total_anomalies}\n"
        f"Total alerts: {stats.total_alerts}\n"
        f"  Meter alerts: {stats.meter_alerts}\n"
        f"  TLID alerts : {stats.tlid_alerts}\n"
        f"Models trained: {stats.models_trained}\n"
        f"TLID rows written: {stats.tlid_rows_written}\n"
        f"{'='*60}\n"
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


# ===================== RUN =====================
def run(speed_seconds: float = 0.0) -> None:
    ensure_dir(OUT_DIR)

    alerts_p  = safe_remove(os.path.join(OUT_DIR, ALERTS_FILE))
    meter_p   = safe_remove(os.path.join(OUT_DIR, METER_SCORES_FILE))
    tlid_p    = safe_remove(os.path.join(OUT_DIR, TLID_LOSS_FILE))
    summary_p = safe_remove(os.path.join(OUT_DIR, SUMMARY_FILE))
    debug_p   = safe_remove(os.path.join(OUT_DIR, TLID_DEBUG_FILE))

    cons = load_consumer(CONSUMER_CSV)
    src  = load_source(SOURCE_CSV)

    # Debug TLID overlap
    cons_tlids = set(cons["tlid"].unique())
    src_tlids = set(src["tlid"].unique()) if (src is not None and not src.empty) else set()
    overlap = cons_tlids.intersection(src_tlids)

    debug_lines = [
        "TLID DEBUG",
        "="*60,
        f"Consumer TLIDs: {len(cons_tlids)}",
        f"Source TLIDs  : {len(src_tlids)}",
        f"Overlap TLIDs : {len(overlap)}",
        f"Overlap sample: {sorted(list(overlap))[:10]}",
    ]
    with open(debug_p, "w", encoding="utf-8") as f:
        f.write("\n".join(debug_lines) + "\n")

    tbins = sorted(cons["tbin"].unique())
    bins_per_day = int(pd.Timedelta(days=1) / pd.Timedelta(FREQ))
    train_bins_n = config.train_days * bins_per_day
    live_bins_n  = config.live_days * bins_per_day

    if len(tbins) < (train_bins_n + live_bins_n):
        raise ValueError(f"Not enough bins. Need {train_bins_n + live_bins_n}, have {len(tbins)}")

    train_tbins = tbins[:train_bins_n]
    live_tbins  = tbins[-live_bins_n:]

    logger.info(f"Train: {train_tbins[0]} -> {train_tbins[-1]}")
    logger.info(f"Live : {live_tbins[0]} -> {live_tbins[-1]}")

    cons_train = cons[cons["tbin"].isin(train_tbins)].copy()
    cons_live  = cons[cons["tbin"].isin(live_tbins)].copy()
    src_live   = src[src["tbin"].isin(live_tbins)].copy() if (src is not None and not src.empty) else pd.DataFrame()

    # TRAIN models per meter
    cutoff_train_hist = cons_train["timestamp"].max() - pd.Timedelta(days=config.history_days)
    hist: Dict[str, pd.DataFrame] = {}
    models: Dict[str, Optional[MeterModel]] = {}
    stats = Statistics()

    for mid, h in cons_train.groupby("meter_id", sort=False):
        mid = str(mid)
        h = h[h["timestamp"] >= cutoff_train_hist].copy()
        hist[mid] = h
        mm = train_meter_model(h)
        models[mid] = mm
        if mm is not None:
            stats.models_trained += 1

    # LIVE maps
    cons_live_bins = {t: g for t, g in cons_live.groupby("tbin", sort=False)}
    src_live_bins  = {t: g for t, g in src_live.groupby("tbin", sort=False)} if not src_live.empty else {}

    meter_streak: Dict[str, int] = {}
    tlid_suspicious_streak: Dict[str, int] = {}

    for i, tbin in enumerate(live_tbins):
        if speed_seconds > 0:
            time.sleep(float(speed_seconds))

        stats.live_bins_processed += 1
        c = cons_live_bins.get(tbin, pd.DataFrame())
        s = src_live_bins.get(tbin, pd.DataFrame())

        alerts: List[dict] = []
        meter_out: List[dict] = []

        # Per-meter scoring
        if not c.empty:
            for mid, g in c.groupby("meter_id", sort=False):
                mid = str(mid)
                stats.total_meters_scored += 1

                h_prev = hist.get(mid)
                h = g.copy() if (h_prev is None or h_prev.empty) else pd.concat([h_prev, g], ignore_index=True)
                cutoff = h["timestamp"].max() - pd.Timedelta(days=config.history_days)
                h = h[h["timestamp"] >= cutoff].copy()
                hist[mid] = h

                row = g.sort_values("timestamp").iloc[-1]
                score, anom = score_row(row, models.get(mid))
                if anom == 1:
                    stats.total_anomalies += 1

                stuck = stuck_flag(h)
                zero_m = zero_meter_flag(h)
                flags = rule_flags(row, stuck, zero_m)
                risk = risk_score(anom, flags)

                reasons = []
                if flags["zero_meter"]: reasons.append("ZERO_METER")
                if flags["bypass"]: reasons.append("METER_TAMPERING")
                if flags["stuck"]: reasons.append("METER_STUCK")
                if flags["bad_voltage"]: reasons.append("BAD_VOLTAGE")
                if flags["low_pf"]: reasons.append("LOW_PF")
                if anom == 1: reasons.append("ML_ANOMALY")
                reason_str = ",".join(reasons) if reasons else "NORMAL"

                is_bad = (risk >= config.high_risk_threshold) or flags["bypass"] or (anom == 1) or flags["zero_meter"]
                meter_streak[mid] = (meter_streak.get(mid, 0) + 1) if is_bad else 0

                meter_out.append({
                    "timestamp": tbin,
                    "meter_id": mid,
                    "tlid": normalize_id(row.get("tlid", "")),
                    "risk": int(risk),
                    "anomaly": int(anom),
                    "bad_streak": int(meter_streak[mid]),
                    "iforest_score": score,
                    "alert_reason": reason_str,
                })

                if meter_streak[mid] >= config.meter_alert_persist_n and reason_str != "NORMAL":
                    alerts.append({
                        "timestamp": tbin,
                        "type": "METER_ALERT",
                        "meter_id": mid,
                        "tlid": normalize_id(row.get("tlid", "")),
                        "risk": int(risk),
                        "alert_reason": reason_str,
                    })
                    stats.meter_alerts += 1

        if meter_out:
            append_csv(meter_p, pd.DataFrame(meter_out))

        # TLID loss (SOURCE vs CONSUMER)
        bal = tlid_balance_for_bin(c, s)
        if not bal.empty:
            bal2 = bal.copy()
            bal2["timestamp"] = tbin
            append_csv(tlid_p, bal2)
            stats.tlid_rows_written += len(bal2)

            for _, rr in bal.iterrows():
                tlid_str = normalize_id(rr["tlid"])
                if rr["is_suspicious"] == 1:
                    tlid_suspicious_streak[tlid_str] = tlid_suspicious_streak.get(tlid_str, 0) + 1
                else:
                    tlid_suspicious_streak[tlid_str] = 0

                if tlid_suspicious_streak[tlid_str] >= config.tlid_alert_persist_n:
                    alerts.append({
                        "timestamp": tbin,
                        "type": "LINE_TAPPING_ALERT",
                        "meter_id": "MULTIPLE",
                        "tlid": tlid_str,
                        "risk": 75,
                        "alert_reason": "TLID_HIGH_LOSS",
                        "loss_ratio": float(rr["loss_ratio"]) if pd.notna(rr["loss_ratio"]) else np.nan,
                        "loss_kwh": float(rr["loss_kwh"]) if pd.notna(rr["loss_kwh"]) else np.nan,
                        "source_kwh": float(rr["source_kwh"]) if pd.notna(rr["source_kwh"]) else np.nan,
                        "cons_kwh": float(rr["cons_kwh"]) if pd.notna(rr["cons_kwh"]) else np.nan,
                        "meter_count": int(rr.get("meter_count", 0)),
                    })
                    stats.tlid_alerts += 1

        if alerts:
            append_csv(alerts_p, pd.DataFrame(alerts))
            stats.total_alerts += len(alerts)

        if config.live_print_enabled and (i % max(1, int(config.live_print_every_bins)) == 0):
            if alerts:
                types = {}
                for a in alerts:
                    types[a["type"]] = types.get(a["type"], 0) + 1
                print(f"{pd.Timestamp(tbin)}  ALERT  ({', '.join([f'{k}={v}' for k, v in types.items()])})")
            else:
                print(f"{pd.Timestamp(tbin)}  OK")

    save_summary(stats, summary_p)
    logger.info(f"Done. Outputs in: {OUT_DIR}")


if __name__ == "__main__":
    run(speed_seconds=1)
