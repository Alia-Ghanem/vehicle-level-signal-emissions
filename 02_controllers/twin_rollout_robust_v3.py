"""
twin_rollout_robust_v3.py: model-mismatch robustness and computing time of the rollout controller (06C_v3e).

In twin_rollout_v3.py the what-if twin is an exact copy of the closed-loop simulation: same calibrated driver parameters
and, through the saved random-number state, the same driver noise. A real twin is never that exact. This script re-runs
the closed loop on the held-out recordings (evaluation seed 0) with a what-if model that differs from the "real"
intersection:
  rng     - the what-if draws its own driver noise (the random-number state is removed from the observed state; the
            what-if keeps its own seed), everything else identical;
  default - the what-if is UNCALIBRATED: SUMO's default Krauss parameters (accel 2.6, decel 4.5, tau 1.0, minGap 2.5,
            speedFactor 1.0, sigma 0.5) instead of the city's calibrated ones (05B), and its own driver noise; the
            vehicles already on the approaches keep their individual speed factor rescaled by 1.0 / calibrated speedFactor.
  exact   - the what-if as in twin_rollout_v3.py (used with the information options below).
Information that a real corridor twin would NOT have exactly (option INFO, e.g. "j5u", "j5a"):
  j<s>    - the entry times of the upstream (look-ahead) vehicles carry a Gaussian error with sd s seconds;
  u       - the exit movement of every synthetic (look-ahead and template) vehicle is unknown: it is drawn from the turning
            shares of the vehicles of the same approach that LEFT the intersection in the last 10 min (exit time < t), so
            no movement of a vehicle still in or before the intersection is used;
  a       - as u, and the movement of the vehicles already on the entry approaches is unknown too (their destination in
            the what-if is re-drawn the same way; conservative - the lane a vehicle uses often reveals it);
  m<p>    - (optional suffix) the upstream detector misses p % of the look-ahead vehicles (each dropped at random).
It also records the wall-clock time of every decision (all candidate what-if simulations of one green onset, one core).
Usage: python3 twin_rollout_robust_v3.py exact|rng|default VAR:DELTA[:INFO] ...
Writes processed/06C_v3e_rollout_robust_<mismatch>_<var>_d<delta>[_<info>]_vehicles.csv.gz, tables/..._decisions.csv;
plans are named rollout_<var>_d<delta>__<mismatch>[__<info>].
"""
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "notebooks_v2"))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dtv2_sumo as S
import twin_rollout_v3 as RO

MISMATCH = None          # set per job
INFO = None              # dict(sigma=..., move="u"|"a") or None
TIMES = []               # (what-if time at load, wall seconds) of every candidate simulation in this process
_RNG = re.compile(r"<rngState\b[^>]*/>|<rngState\b.*?</rngState>", re.S)      # the whole random-number block of a state file


class TwinMismatch(RO.Twin):
    def __init__(self, p, par, wd, progs, seed):
        super().__init__(p, par, wd, progs, seed)
        self.par = par

    def _perturb(self):
        con = self.con
        if INFO is not None and INFO["move"] == "a":            # destinations of the vehicles on the entry approaches unknown
            t = con.simulation.getTime(); rng = np.random.default_rng(int(t * 10) + 31)
            for vid in con.vehicle.getIDList():
                e = con.vehicle.getRoadID(vid)
                if e.startswith("arm") and e.endswith("_in"):
                    try:
                        con.vehicle.changeTarget(vid, f"arm{draw_exit(self.p, t, int(e[3:-3]), rng)}_out")
                    except Exception:
                        pass
        if MISMATCH != "default":
            return
        d = S.DEFAULT
        for ty in con.vehicletype.getIDList():
            h = S.HEAVY.get(ty, {"accel_f": 1.0, "decel_f": 1.0})
            con.vehicletype.setAccel(ty, d["accel"] * h["accel_f"]); con.vehicletype.setDecel(ty, d["decel"] * h["decel_f"])
            con.vehicletype.setTau(ty, d["tau"]); con.vehicletype.setMinGap(ty, d["minGap"])
            con.vehicletype.setImperfection(ty, d["sigma"]); con.vehicletype.setSpeedFactor(ty, d["speedFactor"])
        f = d["speedFactor"] / self.par["speedFactor"]
        for vid in con.vehicle.getIDList():
            con.vehicle.setSpeedFactor(vid, con.vehicle.getSpeedFactor(vid) * f)

    def simulate(self, state, inn, fut_ids, hold, phase, syn):
        t0 = time.perf_counter()
        st = Path(state)
        if MISMATCH in ("rng", "default"):      # the what-if keeps its own random stream
            nr = st.with_name("s_norng.xml"); nr.write_text(_RNG.sub("", st.read_text())); st = nr
        orig = self.con.simulation.loadState
        self.con.simulation.loadState = lambda path: (orig(path), self._perturb())   # perturb right after every load
        try:
            co2 = super().simulate(st, inn, fut_ids, hold, phase, syn)
        finally:
            self.con.simulation.loadState = orig
        TIMES.append((self.con.simulation.getTime(), time.perf_counter() - t0))
        return co2


RO.Twin = TwinMismatch


def draw_exit(p, t, arm, rng):
    """Exit arm drawn from the turning shares of approach `arm` among vehicles that left before t (last 10 min)."""
    v = p["veh"]; h = v[(v.t1 < t) & (v.t1 >= t - 600)]
    q = h[h.arm_in == arm]
    q = q if len(q) else h
    if not len(q):
        q = v[v.t1 < t]
    if not len(q):
        return arm                                               # nothing has left yet: no information (t >= 120 s makes this rare)
    return int(q.arm_out.iloc[int(rng.integers(len(q)))])


_ARRIVALS = RO.arrivals


def arrivals_info(sid, p, t, variant, rng):
    syn = _ARRIVALS(sid, p, t, variant, rng)
    if INFO is None or not len(syn):
        return syn
    syn = syn.copy(); r = np.random.default_rng(int(t * 10) + 17)    # own stream: the base draws stay identical
    tau = float(variant[4:]) if variant.startswith("look") else (RO.A if variant == "oracle" else 0.0)
    known = (syn.depart < t + tau).to_numpy()
    if INFO["sigma"] > 0 and known.any():
        syn.loc[known, "depart"] = np.clip(syn.depart[known] + r.normal(0, INFO["sigma"], known.sum()), t, t + RO.A - 0.01)
    syn["arm_out"] = [draw_exit(p, t, int(a_), r) for a_ in syn.arm_in]
    if INFO.get("miss", 0) > 0 and known.any():                  # upstream detector misses this share of the look-ahead vehicles
        r2 = np.random.default_rng(int(t * 10) + 23)
        syn = syn[~(known & (r2.random(len(syn)) < INFO["miss"]))]
    return syn


RO.arrivals = arrivals_info


def parse_info(info):
    """'j5u' -> sd 5 s, upstream movements unknown; 'j5a' -> also present vehicles; optional 'm10' -> 10 % missed detections."""
    if not info:
        return None
    m = re.fullmatch(r"j(\d+(?:\.\d+)?)([ua])(?:m(\d+))?", info)
    return dict(sigma=float(m.group(1)), move=m.group(2), miss=int(m.group(3)) / 100 if m.group(3) else 0.0)


def job(sid, seed, variant, delta, mismatch, info=""):
    global MISMATCH, INFO
    MISMATCH = mismatch; TIMES.clear()
    INFO = parse_info(info)
    RO.M.NET_DIR = Path(f"/tmp/dt_mpc_networks_p{os.getpid()}")
    k, dec = RO.closed_loop(sid, RO.M.prep(sid), seed, variant, delta)
    k["plan"] = k.plan + f"__{mismatch}" + (f"__{info}" if info else "")
    n = len(dec)
    if n:
        dec["mismatch"] = mismatch; dec["info"] = info
        # candidate simulations of one decision run back to back; split the time list into consecutive groups
        per = len(TIMES) / n
        dec["decision_wall_s"] = [sum(w for _, w in TIMES[int(round(i * per)):int(round((i + 1) * per))]) for i in range(n)]
        dec["candidates"] = per
    return k, dec


def _worker(*a):
    """Runs in a joblib worker: importing this file as a module applies the Twin patch there (a function pickled from
    __main__ would run with the original Twin - the first robustness run did exactly that and was discarded)."""
    import twin_rollout_robust_v3 as RB
    return RB.job(*a)


if __name__ == "__main__":
    mismatch = sys.argv[1]; t0 = time.time()
    if mismatch == "check":       # one recording, oracle: the stripped random state must still load and run
        k, d = job(RO.HELD[0], 0, "oracle", 0.0, "default")
        print(k.co2_g.sum(), len(k), d[["choice", "decision_wall_s"]].describe())
        sys.exit(0)
    for cfg in sys.argv[2:]:
        var, d, info = (cfg.split(":") + [""])[:3]; d = float(d)
        tag = f"robust_{mismatch}_{var}_d{int(round(100 * d))}" + (f"_{info}" if info else "")
        res = Parallel(n_jobs=RO.N_JOBS)(delayed(_worker)(s, 0, var, d, mismatch, info) for s in RO.HELD)
        assert all(len(r[1]) and r[1].candidates.gt(0).all() for r in res), "what-if patch not applied in the workers"
        pd.concat([r[0] for r in res], ignore_index=True).to_csv(RO.PROC / f"06C_v3e_rollout_{tag}_vehicles.csv.gz", index=False)
        pd.concat([r[1] for r in res], ignore_index=True).to_csv(RO.TAB / f"06C_v3e_rollout_{tag}_decisions.csv", index=False)
        print(f"{tag}: {len(res)} closed-loop runs, {time.time() - t0:.0f}s", flush=True)
