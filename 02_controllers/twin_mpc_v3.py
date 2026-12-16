"""
twin_mpc_v3.py: twin-in-the-loop predictive, emission-aware signal timing (the v3 "distinctive" experiment).

At the start of every 5-min block b >= 1 of every recording the digital twin chooses the signal plan for block b:
  1. demand forecast: arrivals per approach for block b, from the 02K_v2 arm-level forecasts made 5 min ahead
     (out-of-fold, LightGBM+MA4; every forecast origin ends at or before the start of block b);
  2. synthetic demand: the vehicles that actually entered in block b-1 (already observed) are resampled per approach
     to the forecast count, keeping their exit approach and vehicle class, with uniform entry times inside block b;
  3. what-if: the calibrated SUMO model simulates block b-1 (observed vehicles, the plan already chosen for b-1, as
     warm-up) and block b under each candidate: keep the observed fixed-time plan; a Webster plan for the forecast
     flows with the cycle scaled by 0.8, 1.0 or 1.25; or vehicle-actuated control with (max green, max gap) =
     (35 s, 2 s), (60 s, 3 s) or (90 s, 4 s) (pedestrian minimum greens always respected). Programs are switched at
     block boundaries through TraCI;
  4. decision (two-block look-ahead, only the first block's plan is applied, as in model-predictive control): the
     candidate is held for blocks b and b+1, block b+1 demand = the block-b forecast demand repeated (oracle: true
     vehicles); the candidate with the lowest CO2 per vehicle over both blocks ("co2"), the lowest CO2 + NOx, both
     relative to keeping the plan ("co2_nox"), or the lowest delay ("delay").
The chosen plans are then applied to the REAL demand of the whole recording (replayed vehicles) and compared with
the observed control on the same blocks. Two reference forecasts bound the value of the ML forecast:
"persistence" (block b-1 arrivals) and "oracle" (the true vehicles of block b, i.e. a perfect forecast).
Fixed comparators in the same run: Webster on the forecast (webster_fc5), reactive Webster, actuated control.

Run from notebooks_v3/ with the v2 env vars. Writes tables/06C_v3_twin_mpc_*.csv and processed/06C_v3_twin_mpc_vehicles.csv.gz.
"""
import copy
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "notebooks_v2"))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import dtv2_core as C
import dtv2_sumo as S
import sumolib

PROC, TAB = C.OUT_DIR / "processed", C.OUT_DIR / "tables"
N_JOBS = int(os.environ.get("DT_V2_N_JOBS", 4))
BLOCK = 300.0
MULTS = (0.8, 1.0, 1.25)
ACTS = ((35, 2.0), (60, 3.0), (90, 4.0))
YELLOW_T = 3.0             # clearance before a program switch
DRAWS = 2                  # demand draws x SUMO seeds per candidate (oracle: same vehicles, two seeds)
OBJECTIVES = ("co2", "co2_nox", "delay")
VARIANTS = ("ml", "persistence", "oracle")
NET_DIR = Path(os.environ.get("DT_MPC_NET_DIR", "/tmp/dt_mpc_networks"))

trk = pd.read_csv(PROC / "01_v2_tracks.csv.gz"); trk["sid"] = trk.city + "/" + trk.scene
aud = pd.read_csv(TAB / "01_v2_scene_audit.csv"); aud["sid"] = aud.city + "/" + aud.scene; aud = aud.set_index("sid")
scenes = {s.sid: s for s in C.discover_scenes()}
SIDS = [s for s in sorted(aud.index) if s in scenes and scenes[s].light is not None]
ms = C.MOVESTAR_DIR / "MOVESTAR_Python_v1.4"
cols = ["opmode", "CO_g_h", "HC_g_h", "NOx_g_h", "PM25ele_g_h", "PM25org_g_h", "Energy_kJ_h", "CO2_g_h"]
RATES = pd.concat([pd.read_csv(ms / f, header=None, names=cols).assign(cls=c) for c, f in [("car", "EmsRate_1.csv"), ("truck", "EmsRate_2.csv")]])
cal = pd.read_csv(TAB / "05B_v2_calibrated_parameters.csv").set_index("city")
PAR = {c: {p: float(cal.loc[c, p]) for p in S.PARAMS} for c in cal.index}

fc = pd.read_csv(PROC / "02K_v2_predictions.csv.gz")
fc = fc[(fc.target == "arr") & (fc.model_fs == "LGBM+MA4 | own") & (fc.repeat == 0) & (fc.horizon_s == 300)].copy()
fc["w_target"] = fc.w + (fc.horizon_s // C.WINDOW_S).astype(int)
fc["block"] = fc.w_target // 10
FC = fc.groupby(["sid", "block", "arm"]).agg(yhat=("yhat", "sum"), n=("yhat", "size")).reset_index()
FC = FC[FC.n >= 5]; FC["vph"] = FC.yhat.clip(lower=0) * 10 / FC.n * 12      # same scaling as 05B_v2


def prep(sid):
    a = aud.loc[sid]; ts = trk[trk.sid == sid]
    geom = S.scene_geometry(ts, a)
    net = S.build_net(geom, NET_DIR / sid.replace("/", "__"))
    links = S.tls_links(net)
    sig = C.load_signal(scenes[sid].light); sig.t = sig.t + float(a.light_shift_applied_s)
    T = float(a.duration_s)
    nb_ = sumolib.net.readNet(str(net)).getBoundary()
    return dict(a=a, net=net, links=links, T=T, veh=S.replay_vehicles(ts, geom), geom=geom, sig=sig, boundary=tuple(nb_),
                grp=S.phase_groups(a, geom["arms"]), replay=S.replay_program(sig, a, links, T),
                lanes={k: g["lanes_in"] for k, g in geom["arms"].items()})


def arrivals_vph(p, b):
    v = p["veh"]; d = v[(v.depart >= b * BLOCK) & (v.depart < (b + 1) * BLOCK)]
    dur = min(BLOCK, p["T"] - b * BLOCK)
    return (d.groupby("arm_in").size() * 3600 / max(dur, 60)).to_dict()


def ml_vph(sid, b, p):
    f = FC[(FC.sid == sid) & (FC.block == b)]
    return dict(zip(f.arm, f.vph)) if len(f) >= max(2, len(p["lanes"]) - 1) else None


def scaled_webster(flows, p, m):
    mg = S.ped_min_green(p["geom"], p["grp"])
    cyc, g = S.webster(flows, p["lanes"], p["grp"], min_green=mg)
    L = 2 * S.LOST_PER_PHASE
    eff = float(np.clip(m * cyc, 40.0, 150.0)) - L
    tot = g[0] + g[1]
    g2 = {k: max(eff * v / tot, mg[k]) for k, v in g.items()}
    return sum(g2.values()) + L, g2


def synth_block(p, b, flows, rng):
    v = p["veh"]; dur = min(BLOCK, p["T"] - b * BLOCK)
    src = v[(v.depart >= (b - 1) * BLOCK) & (v.depart < b * BLOCK)]
    out = []
    for a, vph in flows.items():
        n = int(round(vph * dur / 3600))
        pool = src[src.arm_in == a]
        if not len(pool):
            pool = v[(v.arm_in == a) & (v.depart < b * BLOCK)]
        if n <= 0 or not len(pool):
            continue
        s = pool.sample(n, replace=True, random_state=int(rng.integers(1 << 30))).copy()
        s["depart"] = np.sort(rng.uniform(b * BLOCK, b * BLOCK + dur, n))
        s["vid"] = [f"s{b}_{a}_{i}" for i in range(n)]
        out.append(s)
    return pd.concat(out, ignore_index=True) if out else v.iloc[:0].copy()


def shifted_replay(p, t0, t_end):
    sig = copy.copy(p["sig"]); sig.t = p["sig"].t - t0
    return S.replay_program(sig, p["a"], p["links"], t_end)


def sim(p, veh, params, tll, t_end, rates=RATES):
    wd = S.temp_dir()
    try:
        return S.vehicle_kpis(S.run(p["net"], veh, params, tll, t_end, wd, seed=0), veh, rates)
    finally:
        S.clean(wd)


import re
import uuid
import xml.etree.ElementTree as ET

import traci


def _tl(xml):
    return re.search(r"<tlLogic.*?</tlLogic>", xml, re.S).group(0)


def plan_key(plan):
    if plan is None or plan[0] == "keep":
        return "replay"
    if plan[0] == "static":
        return f"s{plan[1]:.1f}_{plan[2]:.1f}"
    return f"a{plan[1]}_{plan[2]:.0f}"


def plan_program(p, plan, replay_xml):
    """tlLogic XML (programID = plan_key) for a plan tuple: ('keep',), ('static', cycle, g0, g1), ('act', max_g, gap)."""
    pid = plan_key(plan)
    if pid == "replay":
        return pid, _tl(replay_xml)
    mg = S.ped_min_green(p["geom"], p["grp"])
    if plan[0] == "static":
        x = _tl(S.blockwise_program([(0.0, plan[1], (plan[1], {0: plan[2], 1: plan[3]}))], p["links"], p["grp"], plan[1] - 0.5, prog_id=pid))
        return pid, x
    x = _tl(S.actuated_program(p["links"], p["grp"], min_g=mg, max_g=plan[1])).replace('programID="actuated"', f'programID="{pid}"')
    return pid, x.replace('key="max-gap" value="3.0"', f'key="max-gap" value="{plan[2]:.1f}"')


def _phase_times(tl_xml):
    d = np.array([float(ph.get("duration")) for ph in ET.fromstring(tl_xml).iter("phase")])
    return np.r_[0.0, np.cumsum(d)]


def run_switched(p, veh, params, schedule, replay_xml, t_end, seed=0):
    """SUMO run in which the program of junction C is switched at block starts. schedule: [(t, plan tuple), ...]."""
    progs = {}
    for _, plan in schedule:
        pid, x = plan_program(p, plan, replay_xml); progs[pid] = x
    import dtv3_traci  # noqa: F401  (fast TraCI connection, applied inside the worker process)
    wd = S.temp_dir(); label = uuid.uuid4().hex
    try:
        rou, add, fcd, tri = wd / "r.rou.xml", wd / "t.add.xml", wd / "fcd.xml", wd / "trip.xml"
        S.write_routes(veh, params, rou)
        add.write_text("<additional>\n" + "\n".join(progs.values()) + "\n</additional>")
        cmd = [S.SUMO_BIN, "-n", str(p["net"]), "-r", str(rou), "-a", str(add), "--begin", "0", "--end", f"{t_end + 600:.0f}",
               "--step-length", str(S.STEP), "--fcd-output", str(fcd), "--fcd-output.acceleration", "true",
               "--tripinfo-output", str(tri), "--tripinfo-output.write-unfinished", "true", "--seed", str(seed),
               "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true",
               "--time-to-teleport", "300", "--ignore-route-errors", "true"]
        label, con = dtv3_traci.start(cmd, list(progs), p.get("boundary"))
        rep_t = _phase_times(progs["replay"]) if "replay" in progs else None
        cur = None
        for ts, plan in schedule:                       # jump straight to each switch time (few TraCI calls)
            pid = plan_key(plan)
            if pid != cur and cur is not None and ts - YELLOW_T > con.simulation.getTime():
                con.simulationStep(ts - YELLOW_T)           # clearance: every green of the running program turns yellow
                st = con.trafficlight.getRedYellowGreenState("C")
                con.trafficlight.setRedYellowGreenState("C", st.replace("G", "y").replace("g", "y"))
            if ts > con.simulation.getTime():
                con.simulationStep(ts)
            if pid != cur:
                t = con.simulation.getTime()
                con.trafficlight.setProgram("C", pid)
                if pid == "replay":                        # resume the observed plan where it is at time t
                    k = int(np.clip(np.searchsorted(rep_t, t, side="right") - 1, 0, len(rep_t) - 2))
                    con.trafficlight.setPhase("C", k); con.trafficlight.setPhaseDuration("C", max(rep_t[k + 1] - t, 0.5))
                else:
                    con.trafficlight.setPhase("C", 0)
                cur = pid
        while con.simulation.getMinExpectedNumber() > 0 and con.simulation.getTime() < t_end + 600:
            con.simulationStep(min(con.simulation.getTime() + 300, t_end + 600))
        con.close()
        res = {"fcd": S.read_fcd(fcd), "trip": S.read_tripinfo(tri)}
        return S.vehicle_kpis(res, veh, RATES)
    finally:
        try:
            traci.switch(label); traci.close()
        except Exception:
            pass
        S.clean(wd)


def candidates(p, fl):
    c = {"keep": ("keep",)}
    for m in MULTS:
        cyc, g = scaled_webster(fl, p, m); c[f"webster_x{m}"] = ("static", round(cyc, 1), round(g[0], 1), round(g[1], 1))
    for mg, gap in ACTS:
        c[f"actuated_{mg}_{gap:.0f}"] = ("act", mg, gap)
    return c


def block_kpis(ks):
    k = pd.concat(ks, ignore_index=True)
    return {"veh": len(k) / len(ks), "co2": k.co2_g.mean(), "nox": k.nox_g.mean(), "delay": k.timeLoss.mean(),
            "stops": k.waitingCount.mean()}


def target_vehicles(p, b, var, flows, draw):
    v = p["veh"]; dur = min(BLOCK, p["T"] - b * BLOCK)
    if var == "oracle":
        return v[(v.depart >= b * BLOCK) & (v.depart < b * BLOCK + dur)]
    rng = np.random.default_rng(10_000 * b + 100 * VARIANTS.index(var) + draw)   # common random numbers across candidates
    return synth_block(p, b, flows, rng)


def flows_for(sid, p, var, b):
    return ml_vph(sid, b, p) if var == "ml" else (arrivals_vph(p, b - 1) if var == "persistence" else arrivals_vph(p, b))


def rollouts(sid, p):
    """Rolling-horizon decisions. For block b the twin simulates block b-1 (observed vehicles, the plan ALREADY CHOSEN
    for b-1) as warm-up, then block b with each candidate on the forecast demand. Decisions are sequential, so each
    (forecast, objective) pair has its own rollout; identical sub-problems are cached."""
    city = sid.split("/")[0]; par = PAR[city]; nb = int(np.ceil(p["T"] / BLOCK))
    cache, rows, choices = {}, [], []
    for var in VARIANTS:
        draws = DRAWS
        for obj in OBJECTIVES:
            plans = {}
            for b in range(1, nb):
                dur = min(BLOCK, p["T"] - b * BLOCK)
                fl = flows_for(sid, p, var, b)
                if dur < 60 or not fl:
                    continue
                prev = plans.get(b - 1, ("keep",))
                cands = candidates(p, fl)
                dur2 = min(BLOCK, p["T"] - (b + 1) * BLOCK); dur2 = dur2 if dur2 >= 60 else 0.0
                t0 = (b - 1) * BLOCK; t_end = BLOCK + dur + dur2
                kp = {}
                for name, plan in cands.items():
                    key = (var, b, prev, name if name != "keep" else "keep", plan)
                    if key not in cache:
                        rep = shifted_replay(p, t0, t_end)
                        warm = p["veh"][(p["veh"].depart >= t0) & (p["veh"].depart < b * BLOCK)]
                        ks = []
                        for dr in range(draws):
                            tv = target_vehicles(p, b, var, fl, dr)
                            nxt = (p["veh"][(p["veh"].depart >= (b + 1) * BLOCK) & (p["veh"].depart < (b + 1) * BLOCK + dur2)]
                                   if var == "oracle" else tv[tv.depart < b * BLOCK + dur2].assign(
                                       depart=lambda x: x.depart + BLOCK, vid=lambda x: "n" + x.vid))
                            veh = pd.concat([warm, tv] + ([nxt] if dur2 > 0 else []), ignore_index=True)
                            veh = veh.assign(depart=veh.depart - t0).sort_values("depart").reset_index(drop=True)
                            k = run_switched(p, veh, par, [(0.0, prev), (BLOCK, plan)], rep, t_end, seed=dr)
                            ks.append(k[k.block.isin([1, 2])])
                        cache[key] = block_kpis(ks)
                        rows.append({"sid": sid, "city": city, "block": b, "variant": var, "prev_plan": plan_key(prev),
                                     "candidate": name, "plan": plan_key(plan), **cache[key]})
                    kp[name] = cache[key]
                g = pd.DataFrame(kp).T
                if g.veh.min() == 0:
                    continue
                score = {"co2": g.co2, "delay": g.delay,
                         "co2_nox": g.co2 / g.loc["keep", "co2"] + (g.nox / g.loc["keep", "nox"] if g.loc["keep", "nox"] > 0 else 0)}[obj]
                best = score.astype(float).idxmin()
                plans[b] = cands[best]
                choices.append({"sid": sid, "block": b, "variant": var, "objective": obj, "choice": best,
                                "plan": plan_key(cands[best])})
            yield var, obj, plans
    rollouts.rows, rollouts.choices = rows, choices


def evaluate(sid, p, decided, seeds=(0, 1, 2)):
    city = sid.split("/")[0]; par = PAR[city]; nb = int(np.ceil(p["T"] / BLOCK)); out = []

    def full(label, tll, used):
        for sd in seeds:
            wd = S.temp_dir()
            try:
                k = S.vehicle_kpis(S.run(p["net"], p["veh"], par, tll, p["T"], wd, seed=sd), p["veh"], RATES)
            finally:
                S.clean(wd)
            k["plan"] = label; k["sid"] = sid; k["city"] = city; k["seed"] = sd
            k["plan_in_force"] = k.block.map(used).fillna(False)
            out.append(k)

    def program(plans, label):
        blocks = [(b * BLOCK, min((b + 1) * BLOCK, p["T"]), plans.get(b)) for b in range(nb)]
        return S.blockwise_program(blocks, p["links"], p["grp"], p["T"], prog_id=label, fallback=p["replay"])

    allb = {b: True for b in range(nb)}
    full("observed", p["replay"], allb)
    mlb = {b: ml_vph(sid, b, p) for b in range(1, nb)}
    wfc = {b: scaled_webster(f, p, 1.0) for b, f in mlb.items() if f}
    full("webster_fc5", program(wfc, "wfc"), {b: True for b in wfc})
    wre = {b: scaled_webster(arrivals_vph(p, b - 1), p, 1.0) for b in range(1, nb) if arrivals_vph(p, b - 1)}
    full("webster_reactive", program(wre, "wre"), {b: True for b in wre})
    full("actuated", S.actuated_program(p["links"], p["grp"], min_g=S.ped_min_green(p["geom"], p["grp"])), allb)
    for var, obj, plans in decided:
        sched = [(0.0, ("keep",))] + [(b * BLOCK, plans.get(b, ("keep",))) for b in range(1, nb)]
        for sd in seeds:
            k = run_switched(p, p["veh"], par, sched, p["replay"], p["T"], seed=sd)
            k["plan"] = f"twin_{var}_{obj}"; k["sid"] = sid; k["city"] = city; k["seed"] = sd
            k["plan_in_force"] = k.block.map({b: True for b in plans}).fillna(False)
            out.append(k)
    return pd.concat(out, ignore_index=True)


def per_sid(sid):
    p = prep(sid)
    decided = list(rollouts(sid, p))
    cand, ch = pd.DataFrame(rollouts.rows), pd.DataFrame(rollouts.choices)
    return cand, ch, evaluate(sid, p, decided)


def kpis(d):
    return pd.Series({"vehicles": len(d), "delay_s": d.timeLoss.mean(), "stops": d.waitingCount.mean(),
                      "CO2_g_per_veh": d.co2_g.mean(), "NOx_mg_per_veh": 1000 * d.nox_g.mean()})


if __name__ == "__main__":
    sids = SIDS[: int(sys.argv[1])] if len(sys.argv) > 1 else SIDS
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(per_sid)(s) for s in sids)
    CAND = pd.concat([r[0] for r in res], ignore_index=True); CH = pd.concat([r[1] for r in res], ignore_index=True)
    VEH = pd.concat([r[2] for r in res], ignore_index=True)
    CAND.to_csv(TAB / "06C_v3_twin_mpc_candidates.csv", index=False); CH.to_csv(TAB / "06C_v3_twin_mpc_choices.csv", index=False)
    VEH.to_csv(PROC / "06C_v3_twin_mpc_vehicles.csv.gz", index=False)
    # common blocks: where an ML forecast existed (so every plan made a decision there)
    keys = CH[CH.variant == "ml"][["sid", "block"]].drop_duplicates()
    rows = []
    for plan in VEH.plan.unique():
        d = VEH[VEH.plan == plan].merge(keys, on=["sid", "block"]); b = VEH[VEH.plan == "observed"].merge(keys, on=["sid", "block"])
        kq, kb = kpis(d), kpis(b)
        rows.append({"plan": plan, "recordings": keys.sid.nunique(), "blocks": len(keys), **kq.to_dict(),
                     **{f"{c}_change_%": 100 * (kq[c] / kb[c] - 1) for c in ["delay_s", "stops", "CO2_g_per_veh", "NOx_mg_per_veh"]}})
    R = pd.DataFrame(rows).sort_values("CO2_g_per_veh_change_%"); R.to_csv(TAB / "06C_v3_twin_mpc_summary.csv", index=False)
    print(R.round(2).to_string(index=False))
    print(CH.groupby(["variant", "objective"]).choice.value_counts(normalize=True).unstack().round(2))
    print(f"{len(sids)} recordings, {time.time() - t0:.0f}s")
