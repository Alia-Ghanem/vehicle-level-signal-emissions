"""
twin_maxpressure_v3.py: Max-Pressure signal control as an external baseline for the rollout twin controller (06C_v3g).

Why: the rollout controller (06C_v3e/v3f) is compared with vehicle-actuated control, the field standard. A referee of an
AI journal will also ask for the standard network-control baseline from the literature, Max-Pressure (Varaiya 2013,
Transp. Res. C 36: 177-195), which needs no forecast and no twin, only the queues the drone sees.
Controller (same closed loop, recordings, KPIs and decision blocks as every 06C table): the actuated program of the base
policy is kept for clearance (yellow 3 s) and outside the control window; inside the window (green onsets at
T_START <= t <= T, as the rollout controller) the green of phase group g is held for at least the pedestrian minimum
green mg[g], then every `slot` s the pressure of both phase groups is computed and the green ends only if the other group
has the larger pressure; the green never exceeds `max_g` = 60 s (actuated's maximum, so both share the same bound).
Pressure of a phase group = sum over its green movements (incoming lane, outgoing lane) of n(incoming) - n(outgoing),
n = vehicles on the lane ("count") or halting vehicles, speed < 0.1 m/s ("halting").
Protocol (written 2026-10-10 about 15:16 UTC, before any run of this script; this line corrected at 15:40 UTC because the
first version gave a wrong clock time; the calibration ran 15:17-15:19 and the selection file records 15:19:15):
  * calibration: the 16 calibration recordings, evaluation seed 0, grid slot in {5, 10} s x measure in {count, halting};
  * selection rule = the rule used for the rollout controller: among the configurations whose mean paired delay
    difference vs actuated is <= 0, the lowest mean paired CO2 difference vs actuated (decision blocks); if none
    qualifies, the lowest CO2;
  * held-out: the selected configuration on the 39 held-out recordings, evaluation seeds 0, 1, 2, run once and reported
    whatever the result (tables/06C_v3g_maxpressure_*).
Usage: python3 twin_maxpressure_v3.py check | calibration | select | heldout
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "notebooks_v2"))
import numpy as np
import pandas as pd
import traci
from joblib import Parallel, delayed

import twin_rollout_realistic_v3 as RR

RO = RR.RO; M = RO.M; S = RO.S
PROC, TAB = RO.PROC, RO.TAB
MAX_G = 60.0
GRID = [(5.0, "count"), (5.0, "halting"), (10.0, "count"), (10.0, "halting")]


def tag(slot, measure):
    return f"maxpressure_s{int(slot)}_{measure}"


def movements(R, pid):
    """Green movements (incoming lane, outgoing lane) of the two green phases (program indices 0 and 2)."""
    logic = [lg for lg in R.trafficlight.getAllProgramLogics("C") if lg.programID == pid][0]
    links = R.trafficlight.getControlledLinks("C")
    mv = {}
    for g, ph in ((0, 0), (1, 2)):
        st = logic.phases[ph].state
        mv[g] = sorted({(l[0][0], l[0][1]) for i, l in enumerate(links) if l and st[i] in "Gg"})
    both = set(mv[0]) & set(mv[1])                           # permissive (right turn on red) in both groups: cancels out
    return {g: [m for m in mv[g] if m not in both] for g in mv}


def pressure(R, mv, measure):
    get = R.lane.getLastStepVehicleNumber if measure == "count" else R.lane.getLastStepHaltingNumber
    lanes = {l for m in mv for l in m}; n = {l: get(l) for l in lanes}
    return float(sum(n[i] - n[o] for i, o in mv))


def closed_loop_mp(sid, p, seed, slot, measure, control=True):
    city = sid.split("/")[0]; par = M.PAR[city]; v = p["veh"]
    pid, x = M.plan_program(p, RO.A60, p["replay"])
    mg = S.ped_min_green(p["geom"], p["grp"])
    wd = S.temp_dir("dtmp_"); label = uuid.uuid4().hex; dec = []
    try:
        S.write_routes(v, par, wd / "r.rou.xml")
        (wd / "t.add.xml").write_text("<additional>\n" + x + "\n</additional>")
        fcd, tri = wd / "fcd.xml", wd / "trip.xml"
        cmd = [S.SUMO_BIN, "-n", str(p["net"]), "-r", str(wd / "r.rou.xml"), "-a", str(wd / "t.add.xml"), "--begin", "0",
               "--end", f"{p['T'] + 600:.0f}", "--step-length", str(S.STEP), "--fcd-output", str(fcd), "--fcd-output.acceleration", "true",
               "--tripinfo-output", str(tri), "--tripinfo-output.write-unfinished", "true", "--seed", str(seed),
               "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true",
               "--time-to-teleport", "300", "--ignore-route-errors", "true", "--route-steps", "1", "--save-state.rng", "true"]
        import dtv3_traci
        label, R = dtv3_traci.start(cmd, [pid], p.get("boundary"))
        mv = movements(R, pid)
        last = R.trafficlight.getPhase("C"); t_stop = p["T"] + 600
        on = None                                            # (phase, onset time, next decision time) of a controlled green
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < t_stop:
            R.simulationStep()
            ph = R.trafficlight.getPhase("C"); t = R.simulation.getTime()
            if ph != last:
                last = ph; on = None
                if control and ph in (0, 2) and RO.T_START <= t <= p["T"]:
                    g = 0 if ph == 0 else 1
                    R.trafficlight.setPhaseDuration("C", MAX_G)   # MP decides when the green ends, never beyond MAX_G
                    on = (ph, t, t + mg[g])
                continue
            if on is None or t + 1e-9 < on[2]:
                continue
            g = 0 if on[0] == 0 else 1
            pc, po = pressure(R, mv[g], measure), pressure(R, mv[1 - g], measure)
            end = po > pc
            dec.append({"sid": sid, "seed": seed, "t": t, "phase": on[0], "green_s": t - on[1], "p_current": pc, "p_other": po, "end": end})
            if end:
                R.trafficlight.setPhaseDuration("C", 0.0); on = None
            else:
                on = (on[0], on[1], t + slot)
        R.close()
        k = S.vehicle_kpis({"fcd": S.read_fcd(fcd), "trip": S.read_tripinfo(tri)}, v, M.RATES)
        k["seed"] = seed; k["sid"] = sid; k["city"] = city; k["plan"] = tag(slot, measure) if control else "mp_base_check"
        d = pd.DataFrame(dec); d["plan"] = k["plan"].iloc[0] if len(k) else ""
        return k, d
    finally:
        try:
            traci.switch(label); traci.close()
        except Exception:
            pass
        S.clean(wd)


def job(sid, seed, slot, measure, control=True):
    M.NET_DIR = Path(f"/tmp/dt_mpc_networks_p{os.getpid()}")
    return closed_loop_mp(sid, M.prep(sid), seed, slot, measure, control)


def run_jobs(jobs, out):
    res = Parallel(n_jobs=RO.N_JOBS)(delayed(job)(*j) for j in jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(PROC / f"06C_v3g_maxpressure_{out}_vehicles.csv.gz", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(TAB / f"06C_v3g_maxpressure_{out}_decisions.csv", index=False)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "check":                                     # without control the loop must reproduce continuous actuated
        sid = RO.CAL[0]
        k, _ = job(sid, 0, 5.0, "count", control=False)
        V = pd.read_csv(PROC / "06C_v3_twin_mpc_vehicles.csv.gz"); ref = V[(V.sid == sid) & (V.plan == "actuated") & (V.seed == 0)]
        print("no control:", round(k.co2_g.sum(), 3), "continuous actuated:", round(ref.co2_g.sum(), 3), "vehicles", len(k), len(ref))
        k, d = job(sid, 0, 5.0, "count")
        print("max-pressure:", round(k.co2_g.sum(), 3), "decisions", len(d), "ends", int(d.end.sum()),
              "green lengths at end (s):", d[d.end].green_s.describe().round(1).to_dict())
        sys.exit(0)
    if mode == "calibration":
        run_jobs([(s_, 0, sl, ms) for s_ in RO.CAL for sl, ms in GRID], "calibration")
    if mode in ("calibration", "select"):
        V = pd.read_csv(PROC / "06C_v3g_maxpressure_calibration_vehicles.csv.gz")
        k = RR.kpis(V, [0]); k = k[k.sid.isin(RO.CAL)]
        piv = {m: k.pivot_table(index="sid", columns="plan", values=m) for m in ("co2", "delay_s")}
        plans = [tag(*g) for g in GRID]
        co2 = {p_: float((100 * (piv["co2"][p_] / piv["co2"].actuated - 1)).mean()) for p_ in plans}
        dl = {p_: float((100 * (piv["delay_s"][p_] / piv["delay_s"].actuated - 1)).mean()) for p_ in plans}
        ok = [p_ for p_ in plans if dl[p_] <= 0]
        chosen = min(ok or plans, key=co2.get); sl, ms = [g for g in GRID if tag(*g) == chosen][0]
        sel = {"rule": "among configurations with mean paired delay difference vs actuated <= 0 on the calibration recordings, the lowest "
                       "mean paired CO2 difference vs actuated (decision blocks, seed 0); if none qualifies, the lowest CO2",
               "calibration_co2_mean_diff_vs_actuated_%": co2, "calibration_delay_mean_diff_vs_actuated_%": dl,
               "chosen": chosen, "slot_s": sl, "measure": ms, "max_green_s": MAX_G,
               "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
        json.dump(sel, open(TAB / "06C_v3g_maxpressure_selection.json", "w"), indent=1); print(json.dumps(sel, indent=1))
    if mode == "heldout":
        sel = json.load(open(TAB / "06C_v3g_maxpressure_selection.json"))
        assert not (PROC / "06C_v3g_maxpressure_heldout_vehicles.csv.gz").exists(), "held-out run exists: run once only"
        run_jobs([(s_, sd, sel["slot_s"], sel["measure"]) for s_ in RO.HELD for sd in (0, 1, 2)], "heldout")
        print(f"held-out: {3 * len(RO.HELD)} closed-loop runs, {time.time() - t0:.0f}s")
