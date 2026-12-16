"""
twin_rollout_v3.py: phase-by-phase rollout control with the drone-observed state of the twin (06C_v3e).

Why: 06C_v3c/v3d showed that choosing a signal plan for the next 5 minutes cannot beat vehicle-actuated control unless the
arrival times of the vehicles are known to within about 2 s, which a 5-min forecast cannot give. Arrival times ARE known
that precisely for the vehicles already on the approaches - the drone (or any camera-based twin) sees them. This
controller therefore decides at every green onset, over a short horizon, using the exact current state of the twin.

Rollout (one-step look-ahead on a base policy; Bertsekas' rollout algorithm): the base policy is the vehicle-actuated
controller (max green 60 s, max gap 3 s, pedestrian minimum greens). At every green onset t of the closed-loop simulation:
  1. the state of the simulation (every vehicle's position, speed and route, the signal, and the random-number state,
     so all candidates see the same driver noise) is saved - this is what the twin observes; vehicles that have not yet entered the observed area are removed from the copy;
  2. a second SUMO instance (the what-if twin) loads that state and simulates each candidate action until every cohort
     vehicle (below) has left the network (at most 300 s), so no candidate gains by pushing emissions past the horizon:
     "let actuated decide" (the base policy) or "hold this green for exactly d s" with d in {min green, 20, 35, 50}
     (never below the pedestrian minimum, never above actuated's maximum); after the candidate green, actuated control
     continues in the what-if;
  3. future arrivals inside the what-if (the next A = 120 s, about the two cycles a green decision affects; with A = 45 s
     the objective ignored the later arrivals a long hold delays and the controller lost to actuated on the test
     recording): "tmpl" (the vehicles of the last signal cycle repeated one and two cycles ahead), "tmpl_ml" (the same,
     thinned or topped up per approach to the 5-min ML arm forecast), "none" (only the vehicles already visible),
     "poisson_ml" (calibration2: three independent draws of Poisson arrivals at the ML forecast rate, vehicle exit and
     class drawn from the last 5 min, candidate costs averaged over the draws - a sample-average rollout),
     "look15/30/60" (calibration3: the true arrivals of the next 15/30/60 s - what an upstream detector or the upstream
     intersection of a corridor twin reports - and tmpl_ml after that; an information scenario, not available in SinD),
     "oracle" (the true vehicles; reference only);
  4. objective: the remaining-trip CO2 (NeuralMOVES, the same model as the evaluation) of the cohort - the vehicles
     present at t plus those arriving in the next A s; the candidate replaces actuated only if it is predicted to cut that CO2 by more
     than delta.
The chosen action is applied in the closed-loop simulation, which runs on the recorded vehicles and is scored exactly like
every other policy (fcd -> VSP -> NeuralMOVES CO2 / MOVESTAR NOx), evaluation seeds 0, 1, 2. With no override the loop
reproduces continuous actuated control exactly (checked in __main__ mode "check").
Selection (calibration recordings only, evaluation seed 0; nothing was run on the held-out recordings before it): for
every arrival variant the delta with the lowest MEAN paired CO2 difference vs actuated. The first rule written here
(lowest median change vs the recorded signal) was replaced before any held-out run, because it picked tmpl_ml_d0, which
was worse than actuated in 10 of 16 paired comparisons. The deployable controller is the best variant that uses no
future information (tmpl / tmpl_ml / poisson_ml); look15/30/60 are reported as corridor information scenarios and the
oracle as the ceiling.

Usage (from notebooks_v3/ with the v2 env vars):
  python3 twin_rollout_v3.py check                    one recording, base policy only -> must equal actuated
  python3 twin_rollout_v3.py calibration              variants tmpl/tmpl_ml x delta 0/1/3 % on the calibration recordings
                                                      (screening with evaluation seed 0)
  python3 twin_rollout_v3.py calibration2|calibration3  Poisson sample-average + oracle | upstream look-ahead 15/30/60 s
  python3 twin_rollout_v3.py heldout VAR:DELTA ...     the selected configurations on the held-out recordings (seeds 0, 1, 2)
Writes processed/06C_v3e_rollout_<mode>_vehicles.csv.gz and tables/06C_v3e_rollout_<mode>_decisions.csv.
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
import traci.constants as tc
from joblib import Parallel, delayed

import dtv2_core as C
import dtv2_sumo as S
import dtv3_features as F
import twin_mpc_v3 as M

PROC, TAB = M.PROC, M.TAB
N_JOBS = int(os.environ.get("DT_V2_N_JOBS", 4))
A60 = ("act", 60, 3.0)
H_MAX, A = 400.0, float(os.environ.get("DT_ROLL_A", 120.0))    # the what-if runs until every cohort vehicle has left (at most H_MAX s)
HOLDS = (20.0, 35.0, 50.0)
DRAWS = 3                     # Poisson variants: sample-average over this many arrival draws
T_START = 120.0               # the controller acts once one signal cycle of history exists
split = json.load(open(TAB / "05B_v2_calibration_split.json"))
CAL = sorted(s for c in split.values() for s in c["calibration"] if s in M.SIDS)
HELD = sorted(s for s in M.SIDS if s not in set(CAL))


def last_cycle(p, t):
    cyc = F.causal_cycle(F._green_onsets(p["sig"]), t)
    return cyc if np.isfinite(cyc) and 30 <= cyc <= 200 else 90.0


def arrivals(sid, p, t, variant, rng):
    """Vehicles entering in [t, t + A) inside the what-if."""
    v = p["veh"]
    if variant == "none":
        return v.iloc[:0]
    if variant == "oracle":
        return v[(v.depart >= t) & (v.depart < t + A)]
    if variant.startswith("look"):                              # exact arrivals of the next tau s (upstream detection), template after
        tau = float(variant[4:])
        known = v[(v.depart >= t) & (v.depart < t + tau)]
        rest = arrivals(sid, p, t, "tmpl_ml", rng)
        return pd.concat([known, rest[rest.depart >= t + tau]], ignore_index=True)
    if variant.startswith("poisson"):                           # one draw of a Poisson arrival process per approach
        recent = v[(v.depart >= t - M.BLOCK) & (v.depart < t)]
        fl = M.ml_vph(sid, int(t // M.BLOCK), p) if variant == "poisson_ml" else None
        if fl is None:
            fl = (recent.groupby("arm_in").size() * 3600 / min(M.BLOCK, max(t, 60.0))).to_dict()
        out = []
        for a, vph in fl.items():
            pool = recent[recent.arm_in == a]; n = int(rng.poisson(max(vph, 0.0) * A / 3600.0))
            if n <= 0 or not len(pool):
                continue
            s = pool.sample(n, replace=True, random_state=int(rng.integers(1 << 30))).copy()
            s["depart"] = np.sort(rng.uniform(t, t + A, n)); out.append(s)
        return pd.concat(out, ignore_index=True) if out else v.iloc[:0]
    L = last_cycle(p, t); reps = int(np.ceil(A / L))
    src = v[(v.depart >= t - L) & (v.depart < t)]
    tv = pd.concat([src.assign(depart=src.depart + k * L) for k in range(1, reps + 1)], ignore_index=True)
    tv = tv[(tv.depart >= t) & (tv.depart < t + A)]
    fl = M.ml_vph(sid, int(t // M.BLOCK), p) if variant == "tmpl_ml" else None
    if fl is None:
        return tv
    out = []
    for a, vph in fl.items():
        lam = vph * A / 3600.0; n = int(np.floor(lam) + (rng.random() < lam - np.floor(lam)))
        pool = tv[tv.arm_in == a]
        if n <= 0 or not len(pool):
            continue
        if n <= len(pool):
            out.append(pool.sample(n, replace=False, random_state=int(rng.integers(1 << 30))))
        else:
            ex = pool.sample(n - len(pool), replace=True, random_state=int(rng.integers(1 << 30))).copy()
            ex["depart"] = np.clip(ex.depart + rng.uniform(-2, 2, len(ex)), t, t + A - 0.01)
            out.append(pd.concat([pool, ex], ignore_index=True))
    return pd.concat(out, ignore_index=True) if out else tv.iloc[:0]


class Twin:
    """The what-if SUMO instance: loads the observed state and simulates one candidate action."""

    def __init__(self, p, par, wd, progs, seed):
        self.p, self.wd = p, wd
        vt = [l for l in (wd / "r.rou.xml").read_text().splitlines() if "<vType" in l]
        (wd / "types.rou.xml").write_text("<routes>\n" + "\n".join(vt) + "\n</routes>")
        cmd = [S.SUMO_BIN, "-n", str(p["net"]), "-r", str(wd / "types.rou.xml"), "-a", str(wd / "t.add.xml"),
               "--step-length", str(S.STEP), "--seed", str(1000 + seed), "--no-step-log", "true", "--no-warnings", "true",
               "--duration-log.disable", "true", "--time-to-teleport", "300", "--ignore-route-errors", "true"]
        import dtv3_traci
        self.label, self.con = dtv3_traci.start(cmd, progs, p.get("boundary"))
        self.cls = dict(zip(p["veh"].vid.astype(str), p["veh"].cls))

    def simulate(self, state, inn, fut_ids, hold, phase, syn):
        con = self.con
        con.simulation.loadState(str(state))
        for vid in fut_ids:                                   # loaded but not yet in the observed area
            try:
                con.vehicle.remove(vid)
            except traci.TraCIException:
                pass
        if hold is not None:
            con.trafficlight.setPhaseDuration("C", hold)
        routes = set(con.route.getIDList()); cls = dict(self.cls); added = []
        for i, r in enumerate(syn.itertuples()):
            rid = f"syn_{r.arm_in}_{r.arm_out}"
            try:
                if rid not in routes:
                    con.route.add(rid, [f"arm{r.arm_in}_in", f"arm{r.arm_out}_out"]); routes.add(rid)
                vid = f"w{i}_{r.vid}"
                con.vehicle.add(vid, rid, typeID=r.cls, depart=f"{r.depart:.2f}", departLane="best", departPos="base", departSpeed="max")
                cls[vid] = r.cls; added.append(vid)
            except traci.TraCIException:
                continue
        cohort = set(inn) | set(added); left = set(cohort)
        for vid in inn:
            con.vehicle.subscribe(vid, [tc.VAR_SPEED, tc.VAR_ACCELERATION])
        t_end = con.simulation.getTime() + H_MAX; co2 = 0.0
        while left and con.simulation.getTime() < t_end - 1e-6:     # full remaining trip of every cohort vehicle
            con.simulationStep()
            left.difference_update(con.simulation.getArrivedIDList())
            for vid in con.simulation.getDepartedIDList():
                if vid in cohort:
                    con.vehicle.subscribe(vid, [tc.VAR_SPEED, tc.VAR_ACCELERATION])
            res = con.vehicle.getAllSubscriptionResults()
            if res:
                by = {}
                for vid, d in res.items():
                    if vid not in cohort:
                        continue
                    by.setdefault(cls.get(vid, "car"), []).append((d[tc.VAR_SPEED], d[tc.VAR_ACCELERATION]))
                for c, va in by.items():
                    va = np.asarray(va)
                    co2 += float(C.nm_co2_gps(c if c in C.VSP_COEF else "car", va[:, 0], va[:, 1]).sum()) * S.STEP
        return co2

    def close(self):
        try:
            traci.switch(self.label); traci.close()
        except Exception:
            pass


def closed_loop(sid, p, seed, variant, delta, act=True):
    city = sid.split("/")[0]; par = M.PAR[city]; v = p["veh"]
    pid, x = M.plan_program(p, A60, p["replay"])
    mg = S.ped_min_green(p["geom"], p["grp"])
    wd = S.temp_dir("dtroll_"); label = uuid.uuid4().hex; twin = None; dec = []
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
        if act:
            twin = Twin(p, par, wd, [pid], seed)
        vids = v.vid.astype(str).to_numpy(); dep = v.depart.to_numpy()
        last = R.trafficlight.getPhase("C"); t_stop = p["T"] + 600
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < t_stop:
            R.simulationStep()
            ph = R.trafficlight.getPhase("C")
            if ph == last:
                continue
            last = ph; t = R.simulation.getTime()
            if not act or ph not in (0, 2) or t < T_START or t > p["T"]:
                continue
            g = 0 if ph == 0 else 1; lo, hi = mg[g], max(60.0, mg[g] + 10.0)
            holds = sorted({float(np.clip(h, lo, hi)) for h in (lo, *HOLDS)})
            state = wd / "s.xml"; R.simulation.saveState(str(state))
            inn = list(R.vehicle.getIDList())
            fut = vids[(dep > t - 2) & (dep <= t + 2)]; fut = [f for f in fut if f not in set(inn)]
            rng = np.random.default_rng(int(t * 10) + 7919 * seed)
            syns = [arrivals(sid, p, t, variant, rng) for _ in range(DRAWS if variant.startswith("poisson") else 1)]
            J = {"actuated": np.mean([twin.simulate(state, inn, fut, None, ph, sy) for sy in syns])}   # same draws for every candidate
            for h in holds:
                J[f"hold_{h:.0f}"] = np.mean([twin.simulate(state, inn, fut, h, ph, sy) for sy in syns])
            syn = syns[0]
            best = min(J, key=J.get)
            if best != "actuated" and J[best] < J["actuated"] * (1 - delta):
                R.trafficlight.setPhaseDuration("C", float(best.split("_")[1]))
            else:
                best = "actuated"
            dec.append({"sid": sid, "seed": seed, "variant": variant, "delta": delta, "t": t, "phase": ph, "choice": best,
                        "predicted_gain_%": 100 * (min(J.values()) / J["actuated"] - 1), "visible_vehicles": len(inn), "synthetic": len(syn)})
        R.close()
        k = S.vehicle_kpis({"fcd": S.read_fcd(fcd), "trip": S.read_tripinfo(tri)}, v, M.RATES)
        k["seed"] = seed; k["sid"] = sid; k["city"] = city
        k["plan"] = f"rollout_{variant}_d{int(round(100 * delta))}" if act else "rollout_base_check"
        return k, pd.DataFrame(dec)
    finally:
        if twin is not None:
            twin.close()
        try:
            traci.switch(label); traci.close()
        except Exception:
            pass
        S.clean(wd)


def job(sid, seed, variant, delta, act=True):
    M.NET_DIR = Path(f"/tmp/dt_mpc_networks_p{os.getpid()}")   # jobs of one recording run in parallel: no shared network files
    return closed_loop(sid, M.prep(sid), seed, variant, delta, act)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "check":
        sid = CAL[0]
        k, _ = job(sid, 0, "none", 0.0, act=False)
        V = pd.read_csv(PROC / "06C_v3_twin_mpc_vehicles.csv.gz"); ref = V[(V.sid == sid) & (V.plan == "actuated") & (V.seed == 0)]
        print("closed loop, no override:", k.co2_g.sum(), "continuous actuated:", ref.co2_g.sum(), "vehicles", len(k), len(ref))
        sys.exit(0)
    if mode == "calibration":
        jobs = [(s, 0, var, d) for s in CAL for var in ("tmpl", "tmpl_ml") for d in (0.0, 0.01, 0.03)]   # screening: seed 0
    elif mode == "calibration3":       # third screening: exact arrivals known tau s ahead (upstream detection on a corridor)
        jobs = [(s, 0, f"look{tau}", d) for s in CAL for tau in (15, 30, 60) for d in (0.0, 0.03)]
    elif mode == "calibration2":       # second screening: sample-average (Poisson) arrivals, and the perfect-arrival reference
        jobs = [(s, 0, "poisson_ml", d) for s in CAL for d in (0.0, 0.01, 0.03)] + [(s, 0, "oracle", 0.0) for s in CAL]
    else:                              # heldout: one output file per configuration, so finished ones survive an interruption
        for cfg in sys.argv[2:]:
            var, d = cfg.split(":"); d = float(d); tag = f"heldout_{var}_d{int(round(100 * d))}"
            res = Parallel(n_jobs=N_JOBS)(delayed(job)(s, sd, var, d) for s in HELD for sd in (0, 1, 2))
            pd.concat([r[0] for r in res], ignore_index=True).to_csv(PROC / f"06C_v3e_rollout_{tag}_vehicles.csv.gz", index=False)
            pd.concat([r[1] for r in res], ignore_index=True).to_csv(TAB / f"06C_v3e_rollout_{tag}_decisions.csv", index=False)
            print(f"{tag}: {len(res)} closed-loop runs, {time.time() - t0:.0f}s", flush=True)
        sys.exit(0)
    res = Parallel(n_jobs=N_JOBS)(delayed(job)(*j) for j in jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(PROC / f"06C_v3e_rollout_{mode}_vehicles.csv.gz", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(TAB / f"06C_v3e_rollout_{mode}_decisions.csv", index=False)
    print(f"{len(jobs)} closed-loop runs, {time.time() - t0:.0f}s")
