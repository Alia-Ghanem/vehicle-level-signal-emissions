"""
dtv3_features.py: the F4 feature set of the v3 forecasting benchmark (built on the v2 windows, nothing in v2 is changed).

F4 = F3 (the 104 v2 features) plus four groups, all computed from information available at the end of the current
30-s window (t_now) of the same recording:

1. emission history   the CO2 of the current window and its lags 1-4, 2-min mean and first difference (F3 had none of
                      them, so the direct models never saw past CO2);
2. long history       4-min and 8-min rolling means, an exponentially weighted mean (span 8 windows) and the mean since
                      the start of the recording, for the 7 v2 lag variables and CO2;
3. projected signal   the signal state during the TARGET window, projected from the past: each second tau of the target
                      window is mapped to tau - m*cycle, the latest time not after t_now, and the logged state there is
                      read (cycle = median of the last green-onset intervals before t_now). This is causal: it uses
                      only signal states logged up to t_now. Under fixed-time control it equals the future state;
                      the agreement is measured and reported (06A_v3_signal_projection_agreement.csv);
4. site               one-hot city (each SinD city is one intersection).

The observed future signal state ('fut_*') is also stored, ONLY for an oracle sensitivity row that is labelled as such.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import dtv2_core as C

HIST_VARS = list(dict.fromkeys(C.LAG_VARS + ["motor_co2_g"]))
CO2_HIST = ["motor_co2_g", "motor_co2_g_lag1", "motor_co2_g_lag2", "motor_co2_g_lag3", "motor_co2_g_lag4",
            "motor_co2_g_roll4", "motor_co2_g_diff1"]
PROJ = ["proj_green_frac", "proj_arm0_go_frac", "proj_arm1_go_frac", "proj_arm2_go_frac", "proj_arm3_go_frac",
        "proj_n_changes", "cycle_causal_s"]
FUT = ["fut_green_frac", "fut_arm0_go_frac", "fut_arm1_go_frac", "fut_arm2_go_frac", "fut_arm3_go_frac", "fut_n_changes"]
CITIES = ["Changchun", "Chongqing", "Tianjin", "Xi'an"]


def long_history(win: pd.DataFrame) -> pd.DataFrame:
    win = win.sort_values(["sid", "w"]).copy()
    g = win.groupby("sid", sort=False)
    for v in HIST_VARS:
        win[f"{v}_roll8"] = g[v].transform(lambda s: s.rolling(8, min_periods=1).mean())
        win[f"{v}_roll16"] = g[v].transform(lambda s: s.rolling(16, min_periods=1).mean())
        win[f"{v}_ewm8"] = g[v].transform(lambda s: s.ewm(span=8, adjust=True).mean())
        win[f"{v}_expmean"] = g[v].transform(lambda s: s.expanding().mean())
    return win


def long_hist_cols():
    return [f"{v}_{s}" for v in HIST_VARS for s in ("roll8", "roll16", "ewm8", "expmean")]


def _green_onsets(sig, ch=0):
    s = sig.veh[:, ch]
    return np.array([sig.t[i] for i in range(1, len(s)) if s[i] == 1 and s[i - 1] != 1])


def causal_cycle(onsets, t_now, n_last=3):
    """Median of the last n_last green-onset intervals before t_now (short memory, so a plan change is picked up
    within a few cycles)."""
    past = onsets[onsets <= t_now]
    if len(past) < 2:
        return np.nan
    return float(np.median(np.diff(past[-n_last:])))


def _sig_feats(st, arm_idx, prefix):
    known = st >= 0
    out = {f"{prefix}_green_frac": float(np.mean(st[known] == 1)) if known.any() else np.nan}
    go = np.where(known, np.isin(st, [1, 3]).astype(float), np.nan)
    for a in range(4):
        ch = arm_idx.get(a, [])
        out[f"{prefix}_arm{a}_go_frac"] = float(np.nanmean(go[:, ch])) if ch and np.isfinite(go[:, ch]).any() else np.nan
    out[f"{prefix}_n_changes"] = int((np.diff(st, axis=0) != 0).sum()) if len(st) > 1 else 0
    return out


def _state(sig, times, t_last):
    st = C.state_at(sig, times)
    st[np.asarray(times) > t_last] = -1          # after the last logged change the state is unknown, not forward-filled
    return st


def signal_features_for_scene(sig, arm_idx, win_scene, horizons):
    """Rows: one per (window, horizon) with projected and observed signal features for the target window."""
    rows, agree = [], []
    if sig is None:
        return pd.DataFrame(), pd.DataFrame()
    onsets = _green_onsets(sig)
    t_last = float(sig.t[-1])
    for _, r in win_scene.iterrows():
        t_now = float(r.t_start) + C.WINDOW_S
        cyc = causal_cycle(onsets, t_now)
        for h in horizons:
            tau = float(r.t_start) + h + 0.5 + np.arange(int(C.WINDOW_S))
            actual = _state(sig, tau, t_last)
            rec = {"sid": r.sid, "w": int(r.w), "horizon_s": h, "cycle_causal_s": cyc}
            rec.update(_sig_feats(actual, arm_idx, "fut"))
            if np.isfinite(cyc) and cyc > 0:
                m = np.maximum(np.ceil((tau - t_now) / cyc), 0)
                proj = _state(sig, tau - m * cyc, t_last)
                rec.update(_sig_feats(proj, arm_idx, "proj"))
                ok = (proj >= 0) & (actual >= 0)
                if ok.any():
                    agree.append({"sid": r.sid, "w": int(r.w), "horizon_s": h, "agreement": float(np.mean(proj[ok] == actual[ok])),
                                  "channel_seconds": int(ok.sum())})
            else:
                rec.update({k: np.nan for k in PROJ if k != "cycle_causal_s"})
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(agree)


def arm_index(audit_row, sig):
    try:
        m = json.loads(audit_row["arm_channel_map"])
    except Exception:
        return {}
    return {int(a): [sig.veh_cols.index(c) for c in chans if c in sig.veh_cols] for a, chans in m.items()}


def f4_columns(cols):
    base = C.features_for("F3_full", cols)
    extra = CO2_HIST + long_hist_cols() + PROJ + [f"city_{c}" for c in CITIES]
    return list(dict.fromkeys(base + [c for c in extra if c in cols]))
