"""Analysis of the single held-out run of the PressLight-style baseline (Paper 4 revision).
Same paired design as the revision reruns (revision_analysis_cells.py, cells 21 to 24), restricted to seeds 0 to 2:
  * every controller is paired with the actuated rerun of the same recording and seed (same pipeline, SUMO 1.28.0);
  * only vehicles in the decision blocks (06C_v3_twin_mpc_choices.csv, variant 'ml') are analysed;
  * baseline status b_stop2: the vehicle stopped in at least one of the two other actuated seeds of the triplet;
  * G (baseline stoppers) and C (baseline non-stoppers) in % of the total baseline CO2, net = G + C, rho = -G / C;
  * 95% intervals from 2,000 day-level bootstrap draws (16 days, rng 20261216), the same draws for every controller.
Writes rev/rl/out/presslight_decomposition.csv, presslight_operational.csv, presslight_recording_level.csv."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

WD = Path(os.environ.get("CS_WORKDIR", ".")).resolve(); SO = WD / "rev/sim/out"; OUT = WD / "rev/rl/out"
CH = pd.read_csv("/mnt/project-files/thesis/v3_outputs/tables/06C_v3_twin_mpc_choices.csv")
KEYS = CH[CH.variant == "ml"][["sid", "block"]].drop_duplicates()

def load(f):
    v = pd.read_csv(f); v["vid"] = v.vid.astype(str); return v

R = {c: pd.concat([load(SO / f"{c}_s{s}_vehicles.csv.gz") for s in range(3)], ignore_index=True) for c in ["actuated", "mp", "advmp", "samp"]}
R["presslight"] = load(OUT / "presslight_heldout_vehicles.csv.gz")
assert sorted(R["presslight"].seed.unique()) == [0, 1, 2] and R["presslight"].sid.nunique() == 39
A = R["actuated"].merge(KEYS, on=["sid", "block"]); A["stop"] = (A.waitingCount > 0).astype(float)
Aw = A.pivot_table(index=["sid", "vid"], columns="seed", values="stop")

def build(c):
    out = []
    for s in range(3):
        v = R[c][R[c].seed == s].merge(KEYS, on=["sid", "block"]); a = A[A.seed == s]
        x = v.merge(a[["sid", "vid", "co2_g", "timeLoss", "stopped_s", "waitingCount", "arrival"]], on=["sid", "vid"], suffixes=("", "_a"))
        two = [(s + 1) % 3, (s + 2) % 3]; idx = pd.MultiIndex.from_frame(x[["sid", "vid"]])
        x["b_stop2"] = Aw.loc[idx, two].mean(1).to_numpy(); x["cell_seed"] = s; out.append(x)
    X = pd.concat(out, ignore_index=True); X["day"] = X.sid.str.rsplit("_", n=1).str[0]
    X["d_co2_g"] = X.co2_g - X.co2_g_a; X["d_timeLoss"] = X.timeLoss - X.timeLoss_a; X["d_stopped_s"] = X.stopped_s - X.stopped_s_a
    X["d_stops"] = X.waitingCount - X.waitingCount_a; return X

CTRL = ["mp", "advmp", "samp", "presslight"]
P3 = {c: build(c) for c in CTRL}
days = sorted(P3["mp"].day.unique()); nd = len(days)
DR = np.random.default_rng(20261216).integers(0, nd, size=(2000, nd))

def day_agg(d):
    s = d.b_stop2.astype(bool)
    return pd.DataFrame({"G": (d.d_co2_g * s).groupby(d.day).sum(), "C": (d.d_co2_g * ~s).groupby(d.day).sum(),
                         "T": d.co2_g_a.groupby(d.day).sum()}).reindex(days).fillna(0.0).values

def decomp(t):
    pt = t.sum(0); bs = t[DR].sum(1)
    G, C, Gb, Cb = 100 * pt[0] / pt[2], 100 * pt[1] / pt[2], 100 * bs[:, 0] / bs[:, 2], 100 * bs[:, 1] / bs[:, 2]
    return dict(G=G, C=C, net=G + C, rho=-G / C), dict(G=Gb, C=Cb, net=Gb + Cb, rho=-Gb / Cb)

ci = lambda a: np.percentile(a, [2.5, 97.5])
rows, BS, PT = [], {}, {}
for c in CTRL:
    d = P3[c]; PT[c], BS[c] = decomp(day_agg(d))
    r = dict(ctrl=c, vehicle_cells=len(d), stopper_share=100 * d.b_stop2.astype(bool).mean())
    for k in ["G", "C", "net", "rho"]: r[k] = PT[c][k]; r[k + "_lo"], r[k + "_hi"] = ci(BS[c][k])
    rows.append(r)
for a, b in [("presslight", "mp"), ("presslight", "advmp"), ("samp", "presslight")]:
    r = dict(ctrl=f"{a}-{b}")
    for k in ["G", "C", "net", "rho"]: r[k] = PT[a][k] - PT[b][k]; r[k + "_lo"], r[k + "_hi"] = ci(BS[a][k] - BS[b][k])
    rows.append(r)
DEC = pd.DataFrame(rows); DEC.to_csv(OUT / "presslight_decomposition.csv", index=False)

kp = []
for c in CTRL:
    d = P3[c].copy(); d["tt"] = d.arrival - d.depart; d["tt_a"] = d.arrival_a - d.depart; d["d_tt"] = d.tt - d.tt_a
    for m, dc, base in [("delay_s", "d_timeLoss", "timeLoss_a"), ("stopped_s", "d_stopped_s", "stopped_s_a"), ("stops", "d_stops", "waitingCount_a"), ("travel_time_s", "d_tt", "tt_a")]:
        g = pd.DataFrame({"d": d[dc].groupby(d.day).sum(), "b": d[base].groupby(d.day).sum(), "n": d.groupby("day").size()}).reindex(days).fillna(0).values
        bs = g[DR].sum(1); pt = g.sum(0)
        kp.append(dict(ctrl=c, metric=m, per_vehicle=pt[0] / pt[2], pv_lo=ci(bs[:, 0] / bs[:, 2])[0], pv_hi=ci(bs[:, 0] / bs[:, 2])[1],
                       pct=100 * pt[0] / pt[1], pct_lo=ci(100 * bs[:, 0] / bs[:, 1])[0], pct_hi=ci(100 * bs[:, 0] / bs[:, 1])[1]))
KP = pd.DataFrame(kp); KP.to_csv(OUT / "presslight_operational.csv", index=False)

RC = pd.DataFrame({c: 100 * P3[c].groupby("sid").d_co2_g.sum() / P3[c].groupby("sid").co2_g_a.sum() for c in CTRL})
RC.to_csv(OUT / "presslight_recording_level.csv")
pd.set_option("display.width", 250)
print(DEC.round(2).to_string(index=False)); print(KP.round(2).to_string(index=False))
for a, b in [("presslight", "mp"), ("samp", "presslight")]:
    dd = RC[a] - RC[b]; print(f"recording-level {a}-{b}: median {dd.median():.2f}, {a} lower in {(dd < 0).sum()}/{len(dd)}, Wilcoxon p={wilcoxon(dd).pvalue:.4f}")
print("recordings with CO2 gain:", {c: int((RC[c] < 0).sum()) for c in CTRL})
ps = [dict(ctrl=c, seed=s, net=100 * g.d_co2_g.sum() / g.co2_g_a.sum(), delay=g.d_timeLoss.mean()) for c in CTRL for s, g in P3[c].groupby("cell_seed")]
print(pd.DataFrame(ps).pivot(index="seed", columns="ctrl", values="net").round(2).to_string())
