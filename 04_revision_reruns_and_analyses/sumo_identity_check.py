"""SUMO version check on all held-out actuated runs: rerun actuated control on the 39 held-out recordings with seeds 0 to 2
under SUMO 1.28.0 (this environment) and compare vehicle by vehicle with the stored reruns made under SUMO 1.29.0 (rev/sim/out).
Writes rev/rl/out/sumo_128_vs_129_actuated.csv (one row per recording and seed) and rev/rl/out/actuated_128_s{0,1,2}_vehicles.csv.gz."""
import os, sys
from pathlib import Path
WD = Path(os.environ.get("CS_WORKDIR", ".")).resolve(); sys.path[:0] = [str(WD / "rev/sim"), str(WD / "rev/rl")]
import numpy as np, pandas as pd, multiprocessing as mp, sumolib
import p4rev_sim as P
SO, OUT = WD / "rev/sim/out", WD / "rev/rl/out"

def _act(sid, seed):
    k, _ = P.job("actuated", sid, seed); k["vid"] = k.vid.astype(str); return k

if __name__ == "__main__":
    print("sumolib", sumolib.__version__ if hasattr(sumolib, "__version__") else "?")
    jobs = [(s, sd) for sd in (0, 1, 2) for s in P.RO.HELD]
    with mp.get_context("fork").Pool(4, maxtasksperchild=25) as pool: res = pool.starmap(_act, jobs, chunksize=1)
    new = pd.concat(res, ignore_index=True); rows = []
    for sd in (0, 1, 2):
        new[new.seed == sd].to_csv(OUT / f"actuated_128_s{sd}_vehicles.csv.gz", index=False)
        old = pd.read_csv(SO / f"actuated_s{sd}_vehicles.csv.gz"); old["vid"] = old.vid.astype(str)
        m = new[new.seed == sd].merge(old, on=["sid", "vid"], suffixes=("", "_old"), how="outer", indicator=True)
        for sid, g in m.groupby("sid"):
            b = g[g._merge == "both"]
            rows.append(dict(sid=sid, seed=sd, n_new=int((g._merge != "right_only").sum()), n_old=int((g._merge != "left_only").sum()), matched=len(b),
                             max_abs_d_co2_g=float(np.abs(b.co2_g - b.co2_g_old).max()), max_abs_d_timeLoss=float(np.abs(b.timeLoss - b.timeLoss_old).max()),
                             max_abs_d_waiting=float(np.abs(b.waitingCount - b.waitingCount_old).max())))
    T = pd.DataFrame(rows); T.to_csv(OUT / "sumo_128_vs_129_actuated.csv", index=False)
    print(T[["n_new", "n_old", "matched"]].sum().to_dict(), "runs", len(T))
    print("max |dCO2| g", T.max_abs_d_co2_g.max(), "max |d timeLoss| s", T.max_abs_d_timeLoss.max(), "max |d stops|", T.max_abs_d_waiting.max())
    print("runs with all vehicles matched and identical (|dCO2|<1e-6):", int(((T.n_new == T.matched) & (T.n_old == T.matched) & (T.max_abs_d_co2_g < 1e-6)).sum()), "of", len(T))
