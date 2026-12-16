"""
dtv2_core.py: shared code for the leakage-safe v2 pipeline (SinD intersection digital twin).

Everything that more than one v2 notebook needs lives here, so each notebook stays short and
readable. Nothing here touches the original v1 notebooks or their outputs.

Key design decisions (each one fixes an issue from the Q1 review report):
  * Signals and trajectories share ONE clock: t = RawFrameID / 29.97 for lights and
    timestamp_ms / 1000 for tracks (both come from the same raw video frames). No 01A-style
    "patch" that shifts lights only.
  * Light states follow SinD Format.md: 0 = red, 1 = green, 3 = yellow. Each light row is a full
    snapshot; the state holds until the next row (forward fill). The first (often negative-time)
    row is the initial state, not noise.
  * Vehicle and pedestrian light channels are kept apart (Chongqing "..._add_plight" files).
  * Observed vehicle class (agent_type) is kept everywhere; bicycles never enter motor-vehicle
    totals or emissions.
  * Smoothed kinematics (vx, vy, a_lon) from SinD are used directly (no x/y differencing).
  * No position-in-recording features (window_start_sec, window index, time_minute).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Paths (edit here or set environment variables before importing)
# ----------------------------------------------------------------------------------------------
RAW_DIR = Path(os.environ.get("SIND_RAW_DIR", r"D:\SinD full data"))
PROJECT_DIR = Path(os.environ.get("DT_PROJECT_DIR", r"D:\corridor_digital_twin_full_sind_v2_local"))
OUT_DIR = Path(os.environ.get("DT_V2_OUT_DIR", str(PROJECT_DIR / "v2_outputs")))
MOVESTAR_DIR = Path(os.environ.get("MOVESTAR_DIR", str(PROJECT_DIR / "external" / "MOVESTAR-Fuel-and-Emission-Model")))

FPS = 29.97                 # SinD raw frame rate (Format.md)
TRACK_DT = 3.0 / FPS        # smoothed tracks are every 3rd raw frame = 0.1001 s
WINDOW_S = 30.0
HORIZONS_S = [300, 600, 900]   # forecast lead times: 5, 10 and 15 min (each target is the 30-s window that far ahead)
STRESS_HORIZONS_S = []
STOP_SPEED = 0.5            # m/s, below this a vehicle is "stopped"
PARKED_PATH_M = 2.0         # a track that moves < 2 m in total is a parked/static object
MOTOR_CLASSES = ["car", "bus", "truck"]
TWO_THREE_WHEEL = ["motorcycle", "tricycle", "bicycle"]
ALL_CLASSES = MOTOR_CLASSES + TWO_THREE_WHEEL
LIGHT_STATE = {0: "red", 1: "green", 3: "yellow"}


def out(*parts) -> Path:
    p = OUT_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------
# Scene discovery
# ----------------------------------------------------------------------------------------------
@dataclass
class Scene:
    city: str
    scene: str
    folder: Path
    veh: Path | None = None
    ped: Path | None = None
    light: Path | None = None
    veh_meta: Path | None = None
    rec_meta: Path | None = None
    notes: list = field(default_factory=list)

    @property
    def sid(self):
        return f"{self.city}/{self.scene}"


def _is_bad_copy(p: Path) -> bool:
    n = p.name.lower()
    return ("(1)" in n) or n.endswith(".downloading") or ".baiduyun." in n


def discover_scenes(raw_dir: Path = None) -> list[Scene]:
    raw_dir = Path(raw_dir or RAW_DIR)
    scenes = []
    for city_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for sc_dir in sorted(p for p in city_dir.iterdir() if p.is_dir()):
            s = Scene(city_dir.name, sc_dir.name, sc_dir)
            for f in sorted(sc_dir.iterdir()):
                if not f.is_file():
                    continue
                if _is_bad_copy(f):
                    s.notes.append(f"ignored duplicate/partial file {f.name}")
                    continue
                n = f.name.lower()
                if n.startswith("veh_smoothed_tracks"):
                    if s.veh is None or not n.endswith(".zip"):   # prefer the plain .csv; a .csv.zip copy also works
                        s.veh = f
                elif n.startswith("ped_smoothed_tracks"):
                    s.ped = f
                elif n.startswith("veh_tracks_meta"):
                    s.veh_meta = f
                elif n.startswith("recoding_metas") or n.startswith("recording_metas"):
                    s.rec_meta = f
                elif "traffic" in n and "light" in n and n.endswith(".csv"):
                    s.light = f
            if s.light is None:
                s.notes.append("NO traffic-light file: signal features set to NaN")
            if s.veh is not None:
                scenes.append(s)
    return scenes


# ----------------------------------------------------------------------------------------------
# Traffic lights
# ----------------------------------------------------------------------------------------------
@dataclass
class Signal:
    t: np.ndarray                 # change times (s), sorted
    veh: np.ndarray               # (n_rows, n_veh_channels) state codes
    ped: np.ndarray | None        # (n_rows, n_ped_channels) or None
    veh_cols: list
    ped_cols: list
    max_clock_gap_s: float        # |timestamp(ms)/1000 - RawFrameID/FPS| (consistency check)


def load_signal(path: Path) -> Signal | None:
    """Read a SinD traffic-light log onto the TRACK clock.

    The light file's own `timestamp(ms)` is on the same origin as the tracks' `timestamp_ms`,
    but (found while building v2):
      * rows logged before/after the cut recording carry placeholder timestamps (0),
      * Xi'an RawFrameIDs count at 59.94 fps, other cities at 29.97 fps.
    So we fit t = (RawFrameID - offset) / fps_eff on the rows whose timestamps are consistent and
    apply it to ALL rows (placeholders included). No shifting of lights relative to vehicles."""
    if path is None:
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    frame_col = [c for c in df.columns if c.lower().startswith("rawframe")][0]
    ts_col = [c for c in df.columns if c.lower().startswith("timestamp")]
    frame = df[frame_col].astype(float).to_numpy()
    ts = pd.to_numeric(df[ts_col[0]], errors="coerce").to_numpy() / 1000.0 if ts_col else np.full(len(df), np.nan)
    best = None
    for fps_eff in (FPS, 2 * FPS):
        off = np.nanmedian(frame - ts * fps_eff)
        resid = np.abs((frame - off) / fps_eff - ts)
        score = np.nanmedian(resid)
        if best is None or score < best[0]:
            best = (score, fps_eff, off, resid)
    _, fps_eff, off, resid = best
    t_all = (frame - off) / fps_eff
    n_placeholder = int(np.nansum(resid > 0.5) + np.isnan(ts).sum())
    light_cols = [c for c in df.columns if "light" in c.lower()]
    ped_cols = [c for c in light_cols if c.lower().startswith("pedestrian")]
    veh_cols = [c for c in light_cols if c not in ped_cols]
    order = np.argsort(t_all, kind="stable")
    t = t_all[order]
    veh = df[veh_cols].to_numpy()[order].astype(int)
    ped = df[ped_cols].to_numpy()[order].astype(int) if ped_cols else None
    sig = Signal(t, veh, ped, veh_cols, ped_cols, float(np.nanmax(np.where(resid > 0.5, np.nan, resid))) if np.isfinite(resid).any() else np.nan)
    sig.fps_eff, sig.frame_offset, sig.n_placeholder_ts = fps_eff, off, n_placeholder
    return sig


def _state_fractions(t_change, states, w0, w1):
    """Fraction of [w0, w1) spent in each state for every channel (forward-filled step function).
    Time before the first logged row is 'unknown'. Returns dict state -> array(n_channels)."""
    n_ch = states.shape[1]
    res = {k: np.zeros(n_ch) for k in ["red", "green", "yellow", "unknown"]}
    # breakpoints inside the window
    inside = (t_change > w0) & (t_change < w1)
    cuts = np.concatenate([[w0], t_change[inside], [w1]])
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        idx = np.searchsorted(t_change, mid, side="right") - 1
        dur = (b - a) / (w1 - w0)
        if idx < 0:
            res["unknown"] += dur
            continue
        for ch in range(n_ch):
            res[LIGHT_STATE.get(int(states[idx, ch]), "unknown")][ch] += dur
    return res


def signal_window_features(sig: Signal | None, w0: float, w1: float, cycle_s: float) -> dict:
    keys = ["sig_green_frac", "sig_yellow_frac", "sig_red_frac", "sig_unknown_frac",
            "sig_max_green_frac", "sig_n_changes", "sig_time_since_green_onset",
            "sig_cycle_s", "sig_ped_green_frac"]
    if sig is None:
        return {k: np.nan for k in keys}
    fr = _state_fractions(sig.t, sig.veh, w0, w1)
    known = 1.0 - fr["unknown"]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(known > 0, fr["green"] / known, np.nan)
        y = np.where(known > 0, fr["yellow"] / known, np.nan)
        r = np.where(known > 0, fr["red"] / known, np.nan)
    # most recent green onset on any vehicle channel before the window end
    onset = np.nan
    prev = None
    last_on = -np.inf
    for i in range(len(sig.t)):
        if sig.t[i] >= w1:
            break
        cur = sig.veh[i]
        if prev is not None and np.any((cur == 1) & (prev != 1)):
            last_on = sig.t[i]
        prev = cur
    if np.isfinite(last_on):
        onset = w1 - last_on
    out_ = {
        "sig_green_frac": np.nanmean(g), "sig_yellow_frac": np.nanmean(y), "sig_red_frac": np.nanmean(r),
        "sig_unknown_frac": float(np.mean(fr["unknown"])), "sig_max_green_frac": np.nanmax(g) if np.isfinite(g).any() else np.nan,
        "sig_n_changes": int(((sig.t >= w0) & (sig.t < w1)).sum()),
        "sig_time_since_green_onset": onset, "sig_cycle_s": cycle_s, "sig_ped_green_frac": np.nan,
    }
    if sig.ped is not None:
        pf = _state_fractions(sig.t, sig.ped, w0, w1)
        known_p = 1.0 - pf["unknown"]
        out_["sig_ped_green_frac"] = float(np.nanmean(np.where(known_p > 0, pf["green"] / known_p, np.nan)))
    return out_


def estimate_cycle_s(sig: Signal | None) -> float:
    """Median time between successive green onsets of vehicle channel 1."""
    if sig is None:
        return np.nan
    ch = sig.veh[:, 0]
    on = [sig.t[i] for i in range(1, len(ch)) if ch[i] == 1 and ch[i - 1] != 1]
    if len(on) < 2:
        return np.nan
    return float(np.median(np.diff(on)))


# ----------------------------------------------------------------------------------------------
# Geometry helpers: intersection centre, approach arms, turning movement
# ----------------------------------------------------------------------------------------------
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def intersection_frame(veh: pd.DataFrame) -> tuple[float, float, float]:
    """Centre (median position of moving motor vehicles) and dominant road axis theta0 (rad)."""
    m = veh[(veh["speed"] > 2.0) & veh["agent_type"].isin(MOTOR_CLASSES)]
    if len(m) < 100:
        m = veh[veh["speed"] > 2.0]
    cx, cy = float(m["x"].median()), float(m["y"].median())
    hd = np.arctan2(m["vy"].to_numpy(), m["vx"].to_numpy())
    theta0 = float(np.angle(np.mean(np.exp(4j * hd))) / 4.0)   # 4-fold symmetric mean
    return cx, cy, theta0


def arm_of(x, y, cx, cy, theta0):
    ang = np.arctan2(y - cy, x - cx) - theta0
    return (np.floor(((ang + np.pi / 4) % (2 * np.pi)) / (np.pi / 2)).astype(int)) % 4


def _heading_after_distance(xs, ys, d=5.0, reverse=False):
    if reverse:
        xs, ys = xs[::-1], ys[::-1]
    step = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0], np.cumsum(step)])
    k = np.searchsorted(cum, d)
    if k >= len(xs):
        return np.nan, cum[-1]
    h = math.atan2(ys[k] - ys[0], xs[k] - xs[0])
    if reverse:
        h = _wrap(h + math.pi)
    return h, cum[-1]


def classify_turn(dh, path_len, sign=1.0):
    """Turning movement from heading change. sign=+1 means counter-clockwise = left."""
    if not np.isfinite(dh) or path_len < 10:
        return "Others"
    dh = sign * dh
    if abs(dh) < np.deg2rad(30):
        return "StraightCross"
    if abs(dh) > np.deg2rad(150):
        return "Others"
    return "LeftTurn" if dh > 0 else "RightTurn"


# ----------------------------------------------------------------------------------------------
# MOVES operating modes (VSP / STP) - coefficients from MOVES source types as tabulated in
# MOVESTAR VehicleSrcCoeff.csv (Wang, Wu & Scora 2020). Grade = 0 (flat intersections).
# ----------------------------------------------------------------------------------------------
# A, B, C, M, f  (MOVES sourceTypeID in comment)
VSP_COEF = {
    "motorcycle": (0.0251, 0.0, 0.000315, 0.285, 0.285),          # 11 Motorcycle
    "car":        (0.156461, 0.002002, 0.000493, 1.4788, 1.4788),  # 21 Passenger Car
    "truck":      (0.561933, 0.0, 0.001603, 7.64159, 17.1),        # 52 Single-unit short-haul truck
    "bus":        (1.0944, 0.0, 0.003587, 16.556, 17.1),           # 42 Transit bus
    "tricycle":   (0.0251, 0.0, 0.000315, 0.285, 0.285),           # treated like motorcycle (activity only)
}
OPMODES = [0, 1, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 27, 28, 29, 30, 33, 35, 37, 38, 39, 40]


def vsp(cls, v, a):
    A, B, C, M, f = VSP_COEF[cls]
    return (A * v + B * v ** 2 + C * v ** 3 + M * a * v) / f


def opmode(v, a, vspv, a_lag1, a_lag2):
    """Vectorised MOVES operating-mode assignment (same rules as MOVESTAR OMCal)."""
    mph = v * 2.23693629
    acc_mphs = a * 2.23693629
    om = np.full(len(v), -1, dtype=int)
    braking = (acc_mphs <= -2) | ((a_lag1 * 2.23693629 < -1) & (a_lag2 * 2.23693629 < -1))
    idle = (~braking) & (mph < 1)
    om[braking] = 0
    om[idle] = 1
    rest = om < 0
    low = rest & (mph < 25)
    mid = rest & (mph >= 25) & (mph < 50)
    high = rest & (mph >= 50)
    b_low = np.digitize(vspv, [0, 3, 6, 9, 12])               # 0..5
    om[low] = np.array([11, 12, 13, 14, 15, 16])[b_low[low]]
    b_mid = np.digitize(vspv, [0, 3, 6, 9, 12, 18, 24, 30])   # 0..8
    om[mid] = np.array([21, 22, 23, 24, 25, 27, 28, 29, 30])[b_mid[mid]]
    b_hi = np.digitize(vspv, [6, 12, 18, 24, 30])             # 0..5
    om[high] = np.array([33, 35, 37, 38, 39, 40])[b_hi[high]]
    return om


def state_at(sig: Signal, times):
    idx = np.searchsorted(sig.t, np.asarray(times, float), side="right") - 1
    st = np.where(idx[:, None] >= 0, sig.veh[np.clip(idx, 0, None)], -1)
    return st  # (n_times, n_channels), -1 = unknown


def map_channels_to_arms(sig: Signal | None, trk: pd.DataFrame):
    """Data-driven phase-to-approach mapping (replaces the v1 05F 'feasibility' idea).
    For motor vehicles going straight/left that enter during the recording, look at the light state
    of every vehicle channel at the moment they pass the intersection centre. A channel controls an
    arm if that arm's vehicles mostly cross while the channel is green/yellow.
    Returns ({arm: [channel indices]}, DataFrame of green-at-crossing fractions)."""
    if sig is None:
        return {}, pd.DataFrame()
    d = trk[trk["cls"].isin(MOTOR_CLASSES) & trk["movement_derived"].isin(["StraightCross", "LeftTurn"])
            & trk["entered_in_recording"] & trk["t_cross"].notna()]
    if len(d) < 20:
        return {}, pd.DataFrame()
    st = state_at(sig, d["t_cross"].to_numpy())
    go = np.isin(st, [1, 3]).astype(float)
    go[st < 0] = np.nan
    frac = pd.DataFrame(go, columns=sig.veh_cols).groupby(d["arm_in"].to_numpy()).mean()
    frac["n_tracks"] = d.groupby("arm_in").size()
    mapping = {}
    for a, row in frac.drop(columns="n_tracks").iterrows():
        best = row.max()
        if np.isfinite(best) and best >= 0.5:
            mapping[int(a)] = [i for i, v in enumerate(row.to_numpy()) if np.isfinite(v) and v >= best - 0.1]
    return mapping, frac


def _map_conf(sig, trk):
    _, f = map_channels_to_arms(sig, trk)
    if not len(f):
        return np.nan
    return float(f.drop(columns="n_tracks").max(axis=1).mean())


def align_signal_to_tracks(sig: Signal | None, trk: pd.DataFrame, cycle_s: float, min_gain_conf=0.9):
    """Check that lights and vehicles are in sync: vehicles of an arm should cross the centre while
    that arm's channel is green. If the confidence at zero shift is low (< 0.8), search a constant
    shift within +-cycle/2 and apply the smallest |shift| that reaches >= min_gain_conf.
    Returns (signal, shift_s, conf_before, conf_after). A shift is a DATA-QUALITY CORRECTION and is
    reported in the audit table, never applied silently."""
    if sig is None:
        return sig, 0.0, np.nan, np.nan
    c0 = _map_conf(sig, trk)
    if not np.isfinite(c0) or c0 >= 0.8 or not np.isfinite(cycle_s):
        return sig, 0.0, c0, c0
    half = cycle_s / 2.0
    cands = []
    t_orig = sig.t.copy()
    for sh in np.arange(-np.floor(half), np.floor(half) + 1, 1.0):
        sig.t = t_orig + sh
        c = _map_conf(sig, trk)
        if np.isfinite(c):
            cands.append((c, -abs(sh), sh))
    sig.t = t_orig
    if not cands:
        return sig, 0.0, c0, c0
    good = [x for x in cands if x[0] >= min_gain_conf]
    if not good:
        return sig, 0.0, c0, c0
    best = max(good, key=lambda x: (round(x[0], 2), x[1]))
    sig.t = t_orig + best[2]
    return sig, float(best[2]), c0, float(best[0])


def arm_green_fractions(sig: Signal | None, mapping: dict, w0: float, w1: float) -> dict:
    out_ = {f"sig_arm{a}_green_frac": np.nan for a in range(4)}
    if sig is None or not mapping:
        return out_
    fr = _state_fractions(sig.t, sig.veh, w0, w1)
    known = 1.0 - fr["unknown"]
    with np.errstate(invalid="ignore", divide="ignore"):
        go = np.where(known > 0, (fr["green"] + fr["yellow"]) / known, np.nan)
    for a, chans in mapping.items():
        out_[f"sig_arm{a}_green_frac"] = float(np.nanmean(go[chans]))
    return out_


# ----------------------------------------------------------------------------------------------
# NeuralMOVES (Ramirez-Sanchez et al., MIT; pip install neuralmoves, MIT licence) - optional.
# A lookup grid over (speed, acceleration) is evaluated once per class, then every 0.1 s row is
# mapped to its grid cell. Covers cars, light commercial trucks, transit buses and motorcycles.
# ----------------------------------------------------------------------------------------------
NM_SETTINGS = {"temp_C": 25.0, "humid_pct": 60.0, "model_year": 2015}
NM_CLASS = {  # SinD class -> (NeuralMOVES source type, fuel)
    "car": ("Passenger Car", "Gasoline"),
    "truck": ("Light Commercial Truck", "Diesel"),
    "bus": ("Transit Bus", "Diesel"),
    "motorcycle": ("Motorcycles", "Gasoline"),
    "tricycle": ("Motorcycles", "Gasoline"),
}
_NM_V = np.round(np.arange(0.0, 30.01, 0.1), 2)
_NM_A = np.round(np.arange(-6.0, 6.001, 0.05), 3)
_NM_GRID = {}


def neuralmoves_available():
    try:
        import neuralmoves  # noqa: F401
        return True
    except Exception:
        return False


def nm_grid(cls):
    if cls in _NM_GRID:
        return _NM_GRID[cls]
    import neuralmoves
    st, fuel = NM_CLASS[cls]
    V, A = np.meshgrid(_NM_V, _NM_A, indexing="ij")
    rate = neuralmoves.estimate_emissions_timeseries(
        speed_ms=V.ravel(), accel_mps2=A.ravel(), grade_pct=np.zeros(V.size),
        temp=NM_SETTINGS["temp_C"], humid_pct=NM_SETTINGS["humid_pct"],
        model_year=NM_SETTINGS["model_year"], source_type=st, fuel_type=fuel)
    _NM_GRID[cls] = np.asarray(rate, float).reshape(V.shape)
    return _NM_GRID[cls]


def nm_co2_gps(cls, v, a):
    g = nm_grid(cls)
    iv = np.clip(np.rint(v / 0.1).astype(int), 0, len(_NM_V) - 1)
    ia = np.clip(np.rint((a + 6.0) / 0.05).astype(int), 0, len(_NM_A) - 1)
    return g[iv, ia]


# ----------------------------------------------------------------------------------------------
# Scene processing: one pass over the raw files -> window features, track table, opmode activity
# ----------------------------------------------------------------------------------------------
VEH_COLS = ["track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy", "length", "a_lon", "v_lon"]


def _read_tracks(path, cols):
    head = pd.read_csv(path, nrows=0).columns
    use = [c for c in cols if c in head]
    df = pd.read_csv(path, usecols=use)
    df["track_id"] = df["track_id"].astype(str)
    df["t"] = df["timestamp_ms"].astype(float) / 1000.0
    return df


def process_scene(s: Scene, turn_sign: float = 1.0) -> dict:
    veh = _read_tracks(s.veh, VEH_COLS)
    veh["agent_type"] = veh["agent_type"].astype(str).str.strip().str.lower()
    veh["speed"] = np.hypot(veh["vx"], veh["vy"])
    if "a_lon" not in veh:
        veh["a_lon"] = veh.groupby("track_id")["speed"].diff().fillna(0) / TRACK_DT
    veh = veh.sort_values(["track_id", "t"]).reset_index(drop=True)
    duration = float(veh["t"].max())
    n_win = int(duration // WINDOW_S)
    veh["w"] = (veh["t"] // WINDOW_S).astype(int)
    cx, cy, theta0 = intersection_frame(veh)

    # ---- track table ----
    g = veh.groupby("track_id", sort=False)
    trk = g.agg(cls=("agent_type", "first"), t0=("t", "min"), t1=("t", "max"),
                x0=("x", "first"), y0=("y", "first"), x1=("x", "last"), y1=("y", "last"),
                length=("length", "first"), vmax=("speed", "max"), vmean=("speed", "mean")).reset_index()
    trk["path_m"] = g["speed"].sum().to_numpy() * TRACK_DT
    stopped = veh["speed"] < STOP_SPEED
    veh["stop_start"] = stopped & ~stopped.groupby(veh["track_id"]).shift(1, fill_value=True)
    trk["n_stops"] = veh.groupby("track_id", sort=False)["stop_start"].sum().to_numpy()
    trk["stopped_s"] = stopped.groupby(veh["track_id"], sort=False).sum().to_numpy() * TRACK_DT
    hin, hout = [], []
    for tid, d in g:
        xs, ys = d["x"].to_numpy(), d["y"].to_numpy()
        h1, L = _heading_after_distance(xs, ys, 5.0)
        h2, _ = _heading_after_distance(xs, ys, 5.0, reverse=True)
        hin.append(h1); hout.append(h2)
    trk["h_in"], trk["h_out"] = hin, hout
    trk["dh"] = _wrap(trk["h_out"] - trk["h_in"])
    trk["movement_derived"] = [classify_turn(dh, L, turn_sign) for dh, L in zip(trk["dh"], trk["path_m"])]
    trk["arm_in"] = arm_of(trk["x0"].to_numpy(), trk["y0"].to_numpy(), cx, cy, theta0)
    trk["arm_out"] = arm_of(trk["x1"].to_numpy(), trk["y1"].to_numpy(), cx, cy, theta0)
    veh["d_centre"] = np.hypot(veh["x"] - cx, veh["y"] - cy)
    i_min = veh.groupby("track_id", sort=False)["d_centre"].idxmin()
    tc = veh.loc[i_min.to_numpy(), ["track_id", "t", "d_centre"]].rename(columns={"t": "t_cross", "d_centre": "d_min"})
    trk = trk.merge(tc, on="track_id", how="left")
    trk.loc[trk["d_min"] > 15, "t_cross"] = np.nan          # never got near the centre
    trk["entered_in_recording"] = trk["t0"] > 0.5
    trk["w_entry"] = (trk["t0"] // WINDOW_S).astype(int)
    trk["CrossType"] = np.nan
    trk["violation"] = np.nan
    if s.veh_meta is not None:
        m = pd.read_csv(s.veh_meta)
        m["trackId"] = m["trackId"].astype(str)
        m = m.rename(columns={"trackId": "track_id"})[["track_id", "CrossType", "Signal_Violation_Behavior"]]
        trk = trk.drop(columns=["CrossType", "violation"]).merge(m, on="track_id", how="left")
        trk["violation"] = trk["Signal_Violation_Behavior"].astype(str).str.strip()
        trk = trk.drop(columns=["Signal_Violation_Behavior"])
    trk.insert(0, "scene", s.scene); trk.insert(0, "city", s.city)
    # Parked / never-moving objects (path < PARKED_PATH_M over the whole track). In v1 these were
    # counted in vehicle_row_count for the full recording and inflated presence & idle emissions.
    trk["parked"] = trk["path_m"] < PARKED_PATH_M
    parked_ids = set(trk.loc[trk["parked"], "track_id"])
    n_parked_by_w = veh[veh["track_id"].isin(parked_ids)].groupby("w")["track_id"].nunique()
    veh = veh[~veh["track_id"].isin(parked_ids)]

    # ---- per-row opmode activity (motor + 2/3-wheel powered classes) ----
    use_nm = neuralmoves_available()
    act = []
    for cls in ["car", "bus", "truck", "motorcycle", "tricycle"]:
        d = veh[veh["agent_type"] == cls]
        if d.empty:
            continue
        v = d["speed"].to_numpy(); a = d["a_lon"].to_numpy()
        tid = d["track_id"].to_numpy()
        same1 = np.concatenate([[False], tid[1:] == tid[:-1]])
        a1 = np.where(same1, np.concatenate([[0], a[:-1]]), 0.0)
        same2 = np.concatenate([[False, False], tid[2:] == tid[:-2]])
        a2 = np.where(same2, np.concatenate([[0, 0], a[:-2]]), 0.0)
        vv = vsp(cls, v, a)
        om = opmode(v, a, vv, a1, a2)
        # VSP integrals (kW/t x s) and distance per opmode: used by 03B_v2 for the EV energy accounting
        tmp = pd.DataFrame({"w": d["w"].to_numpy(), "opmode": om, "vsp_pos": np.maximum(vv, 0) * TRACK_DT,
                            "vsp_neg": np.minimum(vv, 0) * TRACK_DT, "km": v * TRACK_DT / 1000.0})
        tmp["co2_nm_g"] = nm_co2_gps(cls, v, a) * TRACK_DT if use_nm else np.nan
        c = tmp.groupby(["w", "opmode"]).agg(rows=("w", "size"), co2_nm_g=("co2_nm_g", "sum"), vsp_pos=("vsp_pos", "sum"),
                                             vsp_neg=("vsp_neg", "sum"), km=("km", "sum")).reset_index()
        if not use_nm:
            c["co2_nm_g"] = np.nan
        c["seconds"] = c["rows"] * TRACK_DT
        c["cls"] = cls
        act.append(c.drop(columns="rows"))
    act = pd.concat(act, ignore_index=True) if act else pd.DataFrame(columns=["w", "opmode", "seconds", "cls", "co2_nm_g"])
    act.insert(0, "scene", s.scene); act.insert(0, "city", s.city)

    # ---- window features ----
    rows = []
    sig = load_signal(s.light)
    cycle = estimate_cycle_s(sig)
    sig, light_shift, conf0, conf1 = align_signal_to_tracks(sig, trk, cycle)
    arm_map, arm_map_table = map_channels_to_arms(sig, trk)
    veh["vkm"] = veh["speed"] * TRACK_DT / 1000.0
    motor = veh[veh["agent_type"].isin(MOTOR_CLASSES)]
    by_w_cls = veh.groupby(["w", "agent_type"])
    presence = (by_w_cls.size() * TRACK_DT).unstack(fill_value=0)
    uniq = by_w_cls["track_id"].nunique().unstack(fill_value=0)
    vkm = by_w_cls["vkm"].sum().unstack(fill_value=0)
    mw = motor.groupby("w")
    ent = trk[trk["entered_in_recording"] & ~trk["parked"]]
    ent_cls = ent.groupby(["w_entry", "cls"]).size().unstack(fill_value=0)
    ent_motor = ent[ent["cls"].isin(MOTOR_CLASSES)]
    ent_mov = ent_motor.groupby(["w_entry", "movement_derived"]).size().unstack(fill_value=0)
    ent_arm = ent_motor.groupby(["w_entry", "arm_in"]).size().unstack(fill_value=0)
    if s.veh_meta is not None:
        ent_ct = ent_motor.groupby(["w_entry", "CrossType"]).size().unstack(fill_value=0)
        viol = ent.groupby(["w_entry", "violation"]).size().unstack(fill_value=0)
    ped = None
    if s.ped is not None:
        ped = _read_tracks(s.ped, ["track_id", "frame_id", "timestamp_ms"])
        ped["w"] = (ped["t"] // WINDOW_S).astype(int)
        p_first = ped.groupby("track_id")["t"].min()
        p_entry = (p_first[p_first > 0.5] // WINDOW_S).astype(int).value_counts()

    def gv(df, w, col, default=0.0):
        try:
            return float(df.loc[w, col])
        except KeyError:
            return default

    for w in range(n_win):
        w0, w1 = w * WINDOW_S, (w + 1) * WINDOW_S
        r = {"city": s.city, "scene": s.scene, "sid": s.sid, "w": w, "t_start": w0}
        for c in ALL_CLASSES:
            r[f"pres_s_{c}"] = gv(presence, w, c)
            r[f"uniq_{c}"] = gv(uniq, w, c)
            r[f"entries_{c}"] = gv(ent_cls, w, c)
            r[f"vkm_{c}"] = gv(vkm, w, c)
        r["n_parked"] = float(n_parked_by_w.get(w, 0))
        r["motor_pres_s"] = sum(r[f"pres_s_{c}"] for c in MOTOR_CLASSES)
        r["motor_uniq"] = sum(r[f"uniq_{c}"] for c in MOTOR_CLASSES)
        r["motor_entries"] = sum(r[f"entries_{c}"] for c in MOTOR_CLASSES)
        r["motor_vkm"] = sum(r[f"vkm_{c}"] for c in MOTOR_CLASSES)
        r["all_entries"] = sum(r[f"entries_{c}"] for c in ALL_CLASSES)
        r["all_pres_s"] = sum(r[f"pres_s_{c}"] for c in ALL_CLASSES)
        r["heavy_share"] = (r["pres_s_bus"] + r["pres_s_truck"]) / r["motor_pres_s"] if r["motor_pres_s"] > 0 else 0.0
        r["twowheel_share"] = (r["pres_s_motorcycle"] + r["pres_s_bicycle"] + r["pres_s_tricycle"]) / r["all_pres_s"] if r["all_pres_s"] > 0 else 0.0
        if w in mw.groups:
            d = mw.get_group(w)
            sp = d["speed"].to_numpy(); al = d["a_lon"].to_numpy()
            r["motor_mean_speed"] = float(sp.mean())
            r["motor_p15_speed"] = float(np.percentile(sp, 15))
            r["motor_p85_speed"] = float(np.percentile(sp, 85))
            r["motor_stopped_s"] = float((sp < STOP_SPEED).sum() * TRACK_DT)
            r["motor_stop_events"] = float(d["stop_start"].sum())
            r["motor_hard_brake_s"] = float((al < -2.0).sum() * TRACK_DT)
            r["motor_accel_s"] = float((al > 1.0).sum() * TRACK_DT)
            r["motor_abs_acc"] = float(np.abs(al).mean())
        else:
            for k in ["motor_mean_speed", "motor_p15_speed", "motor_p85_speed"]:
                r[k] = np.nan
            for k in ["motor_stopped_s", "motor_stop_events", "motor_hard_brake_s", "motor_accel_s", "motor_abs_acc"]:
                r[k] = 0.0
        for mv in ["StraightCross", "LeftTurn", "RightTurn", "Others"]:
            r[f"mov_{mv}"] = gv(ent_mov, w, mv)
        for a in range(4):
            r[f"arm{a}_entries"] = gv(ent_arm, w, a)
        if s.veh_meta is not None:
            for mv in ["StraightCross", "LeftTurn", "RightTurn", "Others"]:
                r[f"meta_mov_{mv}"] = gv(ent_ct, w, mv)
            r["red_light_running"] = gv(viol, w, "red-light running")
            r["yellow_light_running"] = gv(viol, w, "yellow-light running")
        if ped is not None:
            pw = ped[ped["w"] == w]
            r["ped_uniq"] = float(pw["track_id"].nunique())
            r["ped_pres_s"] = float(len(pw) * TRACK_DT)
            r["ped_entries"] = float(p_entry.get(w, 0))
        else:
            r["ped_uniq"] = r["ped_pres_s"] = r["ped_entries"] = np.nan
        r.update(signal_window_features(sig, w0, w1, cycle))
        r.update(arm_green_fractions(sig, arm_map, w0, w1))
        rows.append(r)

    win = pd.DataFrame(rows)
    audit = {"city": s.city, "scene": s.scene, "duration_s": duration, "n_windows": n_win,
             "n_tracks": int(len(trk)), "n_parked_tracks": int(trk["parked"].sum()),
             "parked_share_of_motor_time": float(((trk.t1 - trk.t0) * (trk.parked & trk.cls.isin(MOTOR_CLASSES))).sum() / max(1e-9, ((trk.t1 - trk.t0) * trk.cls.isin(MOTOR_CLASSES)).sum())), "has_light": s.light is not None,
             "n_veh_light_channels": 0 if sig is None else len(sig.veh_cols),
             "n_ped_light_channels": 0 if (sig is None or sig.ped is None) else len(sig.ped_cols),
             "light_clock_gap_s": np.nan if sig is None else sig.max_clock_gap_s,
             "cycle_s": cycle, "has_veh_meta": s.veh_meta is not None,
             "light_fps_eff": np.nan if sig is None else sig.fps_eff,
             "light_frame_offset": np.nan if sig is None else sig.frame_offset,
             "light_placeholder_rows": 0 if sig is None else sig.n_placeholder_ts,
             "light_shift_applied_s": light_shift, "sync_conf_before": conf0, "sync_conf_after": conf1,
             "arm_channel_map": json.dumps({str(k): [sig.veh_cols[i] for i in v] for k, v in arm_map.items()}) if sig is not None else "{}",
             "arm_map_min_conf": float(arm_map_table.drop(columns="n_tracks").max(axis=1).min()) if len(arm_map_table) else np.nan,
             "centre_x": cx, "centre_y": cy, "theta0_deg": np.rad2deg(theta0),
             "notes": "; ".join(s.notes)}
    for c in ALL_CLASSES:
        audit[f"tracks_{c}"] = int((trk["cls"] == c).sum())
    if len(arm_map_table):
        arm_map_table = arm_map_table.reset_index().rename(columns={"index": "arm"})
        arm_map_table.insert(0, "scene", s.scene); arm_map_table.insert(0, "city", s.city)
    return {"windows": win, "tracks": trk, "activity": act, "audit": audit, "arm_map": arm_map_table}


# ----------------------------------------------------------------------------------------------
# Supervised table: lags (past only, within scene) + horizon targets
# ----------------------------------------------------------------------------------------------
LAG_VARS = ["motor_entries", "motor_pres_s", "motor_stopped_s", "motor_mean_speed", "all_entries",
            "ped_uniq", "sig_green_frac"]
TARGETS = {
    "motor_entries": "Motor-vehicle flow (veh / 30 s)",
    "motor_pres_s": "Motor-vehicle accumulation (veh-s / 30 s)",
    "motor_stopped_s": "Queue proxy: stopped veh-s / 30 s",
    "motor_mean_speed": "Mean motor-vehicle speed (m/s)",
    "ped_uniq": "Pedestrians present (unique / 30 s)",
}


def add_lags(win: pd.DataFrame, n_lags: int = 4) -> pd.DataFrame:
    win = win.sort_values(["sid", "w"]).copy()
    g = win.groupby("sid", sort=False)
    for v in LAG_VARS:
        if v not in win:
            continue
        for k in range(1, n_lags + 1):
            win[f"{v}_lag{k}"] = g[v].shift(k)
        win[f"{v}_roll4"] = g[v].transform(lambda s: s.rolling(4, min_periods=1).mean())
        win[f"{v}_diff1"] = win[v] - win[f"{v}_lag1"]
    return win


def make_supervised(win: pd.DataFrame, horizons=None, targets=None) -> pd.DataFrame:
    horizons = horizons or HORIZONS_S + STRESS_HORIZONS_S
    targets = targets or list(TARGETS)
    win = win.sort_values(["sid", "w"])
    parts = []
    for h in horizons:
        k = int(h // WINDOW_S)
        d = win.copy()
        g = d.groupby("sid", sort=False)
        for t in targets:
            if t in d:
                d[f"y_{t}"] = g[t].shift(-k)
        d["horizon_s"] = h
        parts.append(d)
    sup = pd.concat(parts, ignore_index=True)
    return sup


# feature groups for ablation (built from column names present)
def feature_groups(cols) -> dict:
    cols = list(cols)
    base_counts = ["motor_entries", "motor_pres_s", "motor_uniq", "all_entries", "all_pres_s", "ped_uniq", "ped_pres_s", "ped_entries"]
    lag_cols = [c for c in cols if any(c.startswith(v + "_") and (("_lag" in c) or c.endswith("_roll4") or c.endswith("_diff1")) for v in LAG_VARS)]
    kin = ["motor_mean_speed", "motor_p15_speed", "motor_p85_speed", "motor_stopped_s", "motor_stop_events",
           "motor_hard_brake_s", "motor_accel_s", "motor_abs_acc", "motor_vkm"]
    sig = ["sig_green_frac", "sig_yellow_frac", "sig_red_frac", "sig_max_green_frac", "sig_n_changes",
           "sig_time_since_green_onset", "sig_cycle_s"] + [f"sig_arm{a}_green_frac" for a in range(4)]
    cls = [c for c in cols if re.match(r"(pres_s|uniq|entries|vkm)_(car|bus|truck|motorcycle|tricycle|bicycle)$", c)] + ["heavy_share", "twowheel_share"]
    mov = [c for c in cols if c.startswith("mov_")] + [c for c in cols if re.match(r"arm\d_entries$", c)]
    keep = lambda L: [c for c in L if c in cols]
    G = {"counts": keep(base_counts), "lags": keep(lag_cols), "kinematics": keep(kin), "signal": keep(sig),
         "class_mix": keep(cls), "movements": keep(mov)}
    return G


FEATURE_SETS = {
    "F0_counts+lags": ["counts", "lags"],
    "F1_+kinematics": ["counts", "lags", "kinematics"],
    "F2_+signal": ["counts", "lags", "kinematics", "signal"],
    "F3_full": ["counts", "lags", "kinematics", "signal", "class_mix", "movements"],
}


def features_for(set_name, cols):
    G = feature_groups(cols)
    out_ = []
    for g in FEATURE_SETS[set_name]:
        out_ += G[g]
    return list(dict.fromkeys(out_))


# ----------------------------------------------------------------------------------------------
# Leakage-safe evaluation utilities
# ----------------------------------------------------------------------------------------------
def group_kfold_shuffled(groups, n_splits=5, seed=0):
    """GroupKFold with a random assignment of groups to folds (balanced by count)."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        yield np.where(f != k)[0], np.where(f == k)[0]


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    err = y - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / ss) if ss > 0 else np.nan
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "n": int(ok.sum())}


def skill(rmse_model, rmse_ref):
    return 1.0 - rmse_model / rmse_ref if rmse_ref > 0 else np.nan


def diebold_mariano(e1, e2, h=1, power=2):
    """DM test with Harvey-Leybourne-Newbold small-sample correction.
    e1, e2: forecast errors of model 1 and 2 (same targets, time-ordered). Negative stat => model 1 better."""
    from scipy import stats
    e1 = np.asarray(e1, float); e2 = np.asarray(e2, float)
    ok = np.isfinite(e1) & np.isfinite(e2)
    d = np.abs(e1[ok]) ** power - np.abs(e2[ok]) ** power
    n = len(d)
    dbar = d.mean()
    def acov(k):
        return np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n
    var = acov(0) + 2 * sum(acov(k) for k in range(1, h))
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(p)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
