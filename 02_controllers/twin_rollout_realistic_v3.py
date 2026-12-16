"""
twin_rollout_realistic_v3.py: the rollout controller redesigned for realistic upstream information (06C_v3e, iteration 2).

Why: with exact upstream arrivals the rollout controller beats actuated control on the held-out recordings (06C_v3e),
but with realistic information - entry-time error sd 5 s and unknown turning movements, "j5u" in
twin_rollout_robust_v3.py - the CO2 gain shrinks to about -4 % and delay is no better than actuated. Two standard
remedies for decisions under uncertain information:
  SAA   - the controller still receives ONE noisy upstream report (the same error draw as the robustness run), but treats
          it as uncertain: every candidate is scored by the average over K plausible versions of the arrivals (report
          + Gaussian error with the known sd; movements re-drawn from the shares of the vehicles that already LEFT the
          intersection), so a hold is chosen only if it wins on average and not on one noisy picture (sample-average
          approximation; picking the minimum of noisy estimates is biased towards false gains - the optimizer's curse);
  guard - an override is allowed only if it also does not increase the predicted total time of the cohort in the
          network (delay guard), so CO2 is not bought with delay; the lowest-CO2 candidate that passes delta and the
          guard is applied, otherwise actuated decides.
Protocol (written before any run of this script; extended at 12:58 UTC before any held-out run, see below):
  * the SAA draws use an ASSUMED entry-time error sd of 5 s (a design constant, not the true error of the run) and
    movements drawn from the turning shares of vehicles that already left; the same draws are used for every candidate
    (common random numbers), so a candidate cannot look better through luckier draws;
  * the delay guard has a tolerance fixed in advance: an override may raise the predicted cohort time in the network by
    at most eps (eps = 0 or 2 %; a strict 0 may reject useful holds because of simulation noise, so both are screened);
  * calibration ("calibration", run 12:42): look60, info j5u, exact what-if, evaluation seed 0, the 16 calibration
    recordings, (K, eps, delta) = (1, off, 3 %) [= the first design], (1, 0, 3 %), (3, 0, 3 %), (3, 0, 6 %);
    "calibration2" (added 12:58, after the user asked for a pre-set guard margin, before any held-out run of this
    design): (1, 2 %, 3 %), (3, 2 %, 3 %);
  * rule: among the configurations whose mean paired delay difference vs actuated on the calibration recordings is
    <= 0, the lowest mean paired CO2 difference vs actuated (decision blocks); if none qualifies, the lowest CO2;
  * held-out, run ONCE with the chosen configuration and kept whatever the result, one file per test:
      T1 look60, exact what-if, info j5u (5 s error, movements unknown);
      T2 look60, uncalibrated what-if ("default"), info j5am10 (5 s error, all movements unknown, 10 % of the upstream
         vehicles missed by the detector; 10 % is an assumed stress value) - every uncertainty at once;
      T3 look60, exact what-if, info j10u (true error 10 s while the controller assumes 5 s - mis-specified error);
      T4 look30, exact what-if, info j5u;
  * success criteria, fixed before the held-out run (unit = held-out recording, evaluation seed 0; 95 % percentile
    bootstrap CI of the mean paired difference vs actuated; Wilcoxon signed-rank, Holm within each metric):
      C1 (T1) CO2 below actuated: CI upper bound < 0 and Holm p < 0.05;
      C2 (T2) the same as C1, AND more than half of the recordings better, AND the day-clustered CI (16 days) < 0;
      C3 (T1, T2) delay: an improvement is claimed only if its CI upper bound < 0; "no considerable increase" means
         the CI upper bound <= +5 %; otherwise the delay increase is reported as a cost of the design;
      C4 the CI, p-value and n of every comparison are reported (tables/06C_v3f_realistic_heldout_summary.csv);
      C5 no setting is changed after the held-out results are seen.
  The held-out recordings were already used to report the first design under realistic information
  (twin_rollout_robust_v3.py); this second design iteration was developed and selected on the calibration recordings
  only and is disclosed as such.
Usage: python3 twin_rollout_realistic_v3.py calibration | calibration2 | select | heldout | analyse
Writes processed/06C_v3f_realistic_<mode>_vehicles.csv.gz, tables/06C_v3f_realistic_<mode>_decisions.csv,
tables/06C_v3f_realistic_{calibration_summary.csv,selection.json,heldout_summary.csv,criteria.csv}
"""
import json
import os
import re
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
import twin_rollout_robust_v3 as RB

RO = RB.RO; M = RO.M; S = RO.S
PROC, TAB = RO.PROC, RO.TAB
CAL_CFGS = [(1, False, 0.03), (1, True, 0.03), (3, True, 0.03), (3, True, 0.06)]   # guard True = eps 0
CAL2_CFGS = [(1, 0.02, 0.03), (3, 0.02, 0.03)]
ASSUMED_SIGMA = 5.0     # entry-time error sd the controller assumes for its SAA draws (design constant)
HELD_TESTS = [("T1", "exact", "look60", "j5u"), ("T2", "default", "look60", "j5am10"), ("T3", "exact", "look60", "j10u"),
              ("T4", "exact", "look30", "j5u")]


def eps_of(guard):
    """guard: False/None = off, True = 0 (strict), a float = tolerance on the predicted cohort time."""
    return None if guard is False or guard is None else (0.0 if guard is True else float(guard))


def gtag(guard):
    e = eps_of(guard)
    return "" if e is None else ("g" if e == 0 else f"g{int(round(100 * e))}")


def sim2(twin, state, inn, fut_ids, hold, syn):
    """Twin.simulate of twin_rollout_v3 with the what-if mismatch of twin_rollout_robust_v3; returns (CO2 g, cohort time s)."""
    con = twin.con; st = Path(state)
    if RB.MISMATCH in ("rng", "default"):
        nr = st.with_name("s_norng.xml"); nr.write_text(RB._RNG.sub("", st.read_text())); st = nr
    con.simulation.loadState(str(st)); twin._perturb()
    for vid in fut_ids:
        try:
            con.vehicle.remove(vid)
        except traci.TraCIException:
            pass
    if hold is not None:
        con.trafficlight.setPhaseDuration("C", hold)
    routes = set(con.route.getIDList()); cls = dict(twin.cls); added = []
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
    t_end = con.simulation.getTime() + RO.H_MAX; co2 = 0.0; tt = 0.0
    while left and con.simulation.getTime() < t_end - 1e-6:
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
                tt += len(va) * S.STEP
    return co2, tt


def draws(sid, p, t, variant, rng, K):
    """The single noisy upstream report (as in the robustness run) and, for K > 1, K plausible versions of it."""
    obs = RB.arrivals_info(sid, p, t, variant, rng)
    if K <= 1 or not len(obs):
        return [obs]
    tau = float(variant[4:]) if variant.startswith("look") else 0.0
    out = []
    for k in range(K):
        r = np.random.default_rng(int(t * 10) + 104729 * (k + 1))
        s = obs.copy(); known = (s.depart < t + tau).to_numpy()
        if known.any():
            s.loc[known, "depart"] = np.clip(s.depart[known] + r.normal(0, ASSUMED_SIGMA, known.sum()), t, t + RO.A - 0.01)
        s["arm_out"] = [RB.draw_exit(p, t, int(a_), r) for a_ in s.arm_in]
        out.append(s)
    return out


def closed_loop2(sid, p, seed, variant, delta, K, guard):
    city = sid.split("/")[0]; par = M.PAR[city]; v = p["veh"]
    pid, x = M.plan_program(p, RO.A60, p["replay"])
    mg = S.ped_min_green(p["geom"], p["grp"])
    wd = S.temp_dir("dtreal_"); label = uuid.uuid4().hex; twin = None; dec = []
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
        twin = RB.TwinMismatch(p, par, wd, [pid], seed)
        vids = v.vid.astype(str).to_numpy(); dep = v.depart.to_numpy()
        last = R.trafficlight.getPhase("C"); t_stop = p["T"] + 600
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < t_stop:
            R.simulationStep()
            ph = R.trafficlight.getPhase("C")
            if ph == last:
                continue
            last = ph; t = R.simulation.getTime()
            if ph not in (0, 2) or t < RO.T_START or t > p["T"]:
                continue
            w0 = time.perf_counter()
            g = 0 if ph == 0 else 1; lo, hi = mg[g], max(60.0, mg[g] + 10.0)
            holds = sorted({float(np.clip(h, lo, hi)) for h in (lo, *RO.HOLDS)})
            state = wd / "s.xml"; R.simulation.saveState(str(state))
            inn = list(R.vehicle.getIDList())
            fut = vids[(dep > t - 2) & (dep <= t + 2)]; fut = [f for f in fut if f not in set(inn)]
            rng = np.random.default_rng(int(t * 10) + 7919 * seed)
            syns = draws(sid, p, t, variant, rng, K)
            Jc, Jt = {}, {}
            for c, h in [("actuated", None)] + [(f"hold_{h:.0f}", h) for h in holds]:
                vals = np.array([sim2(twin, state, inn, fut, h, sy) for sy in syns])   # same draws for every candidate
                Jc[c], Jt[c] = vals[:, 0].mean(), vals[:, 1].mean()
            eps = eps_of(guard)
            ok = {c: Jc[c] for c in Jc if c != "actuated" and Jc[c] < Jc["actuated"] * (1 - delta)
                  and (eps is None or Jt[c] <= Jt["actuated"] * (1 + eps))}
            best = min(ok, key=ok.get) if ok else "actuated"
            if best != "actuated":
                R.trafficlight.setPhaseDuration("C", float(best.split("_")[1]))
            dec.append({"sid": sid, "seed": seed, "variant": variant, "delta": delta, "K": K, "guard_eps": eps, "t": t, "phase": ph,
                        "choice": best, "predicted_co2_gain_%": 100 * (Jc[best] / Jc["actuated"] - 1),
                        "predicted_time_change_%": 100 * (Jt[best] / Jt["actuated"] - 1), "visible_vehicles": len(inn),
                        "decision_wall_s": time.perf_counter() - w0})
        R.close()
        k = S.vehicle_kpis({"fcd": S.read_fcd(fcd), "trip": S.read_tripinfo(tri)}, v, M.RATES)
        k["seed"] = seed; k["sid"] = sid; k["city"] = city
        return k, pd.DataFrame(dec)
    finally:
        if twin is not None:
            twin.close()
        try:
            traci.switch(label); traci.close()
        except Exception:
            pass
        S.clean(wd)


def job(sid, seed, mismatch, variant, delta, info, K, guard):
    RB.MISMATCH = mismatch; RB.INFO = RB.parse_info(info)
    M.NET_DIR = Path(f"/tmp/dt_mpc_networks_p{os.getpid()}")
    k, dec = closed_loop2(sid, M.prep(sid), seed, variant, delta, K, guard)
    tag = f"rollout_{variant}_d{int(round(100 * delta))}__{mismatch}__{info}__K{K}{gtag(guard)}"
    k["plan"] = tag; dec["plan"] = tag; dec["mismatch"] = mismatch; dec["info"] = info
    return k, dec


def _worker(*a):
    import twin_rollout_realistic_v3 as RR      # module import in the worker: the patches of twin_rollout_robust_v3 apply
    return RR.job(*a)


def kpis(V, seed_set):
    """Per recording and plan, decision blocks (same keys as every twin table): CO2, NOx, delay; actuated reference."""
    CH = pd.read_csv(TAB / "06C_v3_twin_mpc_choices.csv"); keys = CH[CH.variant == "ml"][["sid", "block"]].drop_duplicates()
    A = pd.read_csv(PROC / "06C_v3_twin_mpc_vehicles.csv.gz"); A = A[(A.plan == "actuated") & A.seed.isin(seed_set)]
    X = pd.concat([V, A], ignore_index=True).merge(keys, on=["sid", "block"])
    return (X.groupby(["sid", "city", "plan", "seed"]).agg(co2=("co2_g", "mean"), nox=("nox_g", "mean"), delay_s=("timeLoss", "mean"))
            .reset_index().groupby(["sid", "city", "plan"]).mean(numeric_only=True).reset_index().drop(columns="seed"))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def boot(x, n=5000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(k, plans, unit="recording"):
    from scipy.stats import wilcoxon
    rows = []
    for metric in ["co2", "nox", "delay_s"]:
        piv = k.pivot_table(index="sid", columns="plan", values=metric)
        for p_ in plans:
            if p_ not in piv:
                continue
            dd = 100 * (piv[p_] / piv.actuated - 1)
            if unit == "day":
                dd = dd.groupby(dd.index.str.rsplit("_", n=1).str[0]).mean()
            dd = dd.dropna(); lo, hi = boot(dd)
            rows.append({"metric": metric, "plan": p_, "unit": unit, "n": len(dd), "mean_diff_vs_actuated_%": float(dd.mean()),
                         "ci95_low_%": lo, "ci95_high_%": hi, "median_diff_%": float(dd.median()), "share_better": float((dd < 0).mean()),
                         "wilcoxon_p": wilcoxon(dd).pvalue if (dd != 0).any() else np.nan})
    return pd.DataFrame(rows)


def parse(tag):
    """(K, guard, delta) from a plan tag rollout_<var>_d<delta>__<mismatch>__<info>__K<K>[g[<eps%>]]."""
    m = re.search(r"_d(\d+)__.*__K(\d+)(g(\d*))?$", tag)
    guard = False if m.group(3) is None else (True if m.group(4) == "" else int(m.group(4)) / 100)
    return int(m.group(2)), guard, int(m.group(1)) / 100


def run_jobs(jobs, out):
    res = Parallel(n_jobs=RO.N_JOBS)(delayed(_worker)(*j) for j in jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(PROC / f"06C_v3f_realistic_{out}_vehicles.csv.gz", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(TAB / f"06C_v3f_realistic_{out}_decisions.csv", index=False)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "calibration":
        run_jobs([(s_, 0, "exact", "look60", d, "j5u", K, g) for s_ in RO.CAL for K, g, d in CAL_CFGS], "calibration")
    elif mode == "calibration2":
        run_jobs([(s_, 0, "exact", "look60", d, "j5u", K, g) for s_ in RO.CAL for K, g, d in CAL2_CFGS], "calibration2")
    elif mode == "heldout":                                # one file per test, run once with the selected configuration
        sel = json.load(open(TAB / "06C_v3f_realistic_selection.json")); K, g, d = sel["K"], sel["guard"], sel["delta"]
        for name, mm, var, info in HELD_TESTS:
            run_jobs([(s_, 0, mm, var, d, info, K, g) for s_ in RO.HELD], f"heldout_{name}")
            print(f"{name}: {len(RO.HELD)} closed-loop runs, {time.time() - t0:.0f}s", flush=True)
    if mode in ("calibration", "calibration2"):
        print(f"{mode}: {time.time() - t0:.0f}s", flush=True)
    if mode in ("select", "analyse"):
        V = pd.concat([pd.read_csv(f_) for f_ in [PROC / "06C_v3f_realistic_calibration_vehicles.csv.gz",
                                                     PROC / "06C_v3f_realistic_calibration2_vehicles.csv.gz"] if f_.exists()], ignore_index=True)
        k = kpis(V, [0]); k = k[k.sid.isin(RO.CAL)]
        D = pd.concat([pd.read_csv(f_) for f_ in [TAB / "06C_v3f_realistic_calibration_decisions.csv",
                                                     TAB / "06C_v3f_realistic_calibration2_decisions.csv"] if f_.exists()], ignore_index=True)
        cs = compare(k, sorted(set(V.plan)))
        cs = cs.merge(D.groupby("plan").choice.apply(lambda c: float((c != "actuated").mean())).rename("override_share").reset_index(),
                      on="plan", how="left")
        cs.to_csv(TAB / "06C_v3f_realistic_calibration_summary.csv", index=False)
        co2 = cs[cs.metric == "co2"].set_index("plan")["mean_diff_vs_actuated_%"]
        dl = cs[cs.metric == "delay_s"].set_index("plan")["mean_diff_vs_actuated_%"]
        if mode == "select":
            pool = [p_ for p_ in co2.index if dl[p_] <= 0] or list(co2.index)
            chosen = min(pool, key=lambda p_: co2[p_]); K, g, d = parse(chosen)
            json.dump({"rule": "among configurations with mean paired delay difference vs actuated <= 0 on the calibration recordings, "
                               "the lowest mean paired CO2 difference vs actuated (decision blocks, seed 0, look60, info j5u, exact what-if)",
                       "calibration_co2_mean_diff_vs_actuated_%": co2.round(3).to_dict(),
                       "calibration_delay_mean_diff_vs_actuated_%": dl.round(3).to_dict(), "chosen": chosen,
                       "K": K, "guard": g, "delta": d, "assumed_sigma_s": ASSUMED_SIGMA,
                       "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())},
                      open(TAB / "06C_v3f_realistic_selection.json", "w"), indent=1)
            print("chosen:", chosen)
        print(cs.round(3).to_string(index=False))
    if mode == "analyse" and any(PROC.glob("06C_v3f_realistic_heldout_T*_vehicles.csv.gz")):
        sel = json.load(open(TAB / "06C_v3f_realistic_selection.json"))
        tests = {n_: (mm, var, info) for n_, mm, var, info in HELD_TESTS}
        V = pd.concat([pd.read_csv(f_).assign(test=f_.name.split("_heldout_")[1].split("_")[0])
                       for f_ in sorted(PROC.glob("06C_v3f_realistic_heldout_T*_vehicles.csv.gz"))], ignore_index=True)
        E = pd.concat([pd.read_csv(f_) for f_ in sorted(PROC.glob("06C_v3e_rollout_robust_*_vehicles.csv.gz"))], ignore_index=True)
        k = kpis(pd.concat([V.drop(columns="test"), E], ignore_index=True), [0]); k = k[k.sid.isin(RO.HELD)]
        plans = sorted(set(V.plan)) + sorted(set(E.plan))
        # sensitivity added 13:20 UTC (before any held-out result of this design was looked at): 8 of the 16 held-out days
        # share a date and site with a calibration recording; repeat on the held-out recordings of the other 8 days
        day_ = lambda s_: s_.rsplit("_", 1)[0]
        cal_days = {day_(s_) for s_ in RO.CAL}; k_sep = k[~k.sid.map(day_).isin(cal_days)]
        out = pd.concat([compare(k, plans), compare(k, plans, unit="day"),
                         compare(k_sep, plans).assign(unit="recording, days without calibration recordings"),
                         compare(k_sep, plans, unit="day").assign(unit="day, days without calibration recordings")], ignore_index=True)
        out["wilcoxon_p_holm"] = np.nan
        for _, idx in out.groupby(["metric", "unit"]).groups.items():
            out.loc[idx, "wilcoxon_p_holm"] = holm(out.loc[idx, "wilcoxon_p"].fillna(1.0))
        test_of = dict(zip(V.plan, V.test)); out["test"] = out.plan.map(test_of)
        out.to_csv(TAB / "06C_v3f_realistic_heldout_summary.csv", index=False)
        rec = out[out.unit == "recording"].set_index(["plan", "metric"]); day = out[out.unit == "day"].set_index(["plan", "metric"])
        sep = out[out.unit == "recording, days without calibration recordings"].set_index(["plan", "metric"])
        crit = []
        for p_, tname in test_of.items():
            c, dly, dc, dd_, cs_ = (rec.loc[(p_, "co2")], rec.loc[(p_, "delay_s")], day.loc[(p_, "co2")], day.loc[(p_, "delay_s")],
                                    sep.loc[(p_, "co2")])
            row = {"test": tname, "plan": p_, "n_recordings": int(c.n), "co2_mean_%": c["mean_diff_vs_actuated_%"],
                   "co2_ci": f"[{c['ci95_low_%']:.2f}, {c['ci95_high_%']:.2f}]", "co2_p_holm": c.wilcoxon_p_holm, "share_better": c.share_better,
                   "co2_day_ci": f"[{dc['ci95_low_%']:.2f}, {dc['ci95_high_%']:.2f}]", "delay_mean_%": dly["mean_diff_vs_actuated_%"],
                   "delay_ci": f"[{dly['ci95_low_%']:.2f}, {dly['ci95_high_%']:.2f}]", "delay_p_holm": dly.wilcoxon_p_holm,
                   "n_days": int(dc.n), "co2_day_mean_%": dc["mean_diff_vs_actuated_%"], "co2_day_p_holm": dc.wilcoxon_p_holm,
                   "delay_day_mean_%": dd_["mean_diff_vs_actuated_%"], "delay_day_ci": f"[{dd_['ci95_low_%']:.2f}, {dd_['ci95_high_%']:.2f}]",
                   "n_recordings_separate_days": int(cs_.n), "co2_separate_days_mean_%": cs_["mean_diff_vs_actuated_%"],
                   "co2_separate_days_ci": f"[{cs_['ci95_low_%']:.2f}, {cs_['ci95_high_%']:.2f}]",
                   "co2_reduction_supported": bool(c["ci95_high_%"] < 0 and c.wilcoxon_p_holm < 0.05),
                   "co2_robust (C2 rule)": bool(c["ci95_high_%"] < 0 and c.wilcoxon_p_holm < 0.05 and c.share_better > 0.5 and dc["ci95_high_%"] < 0),
                   "delay_improvement_supported": bool(dly["ci95_high_%"] < 0), "no_considerable_delay_increase": bool(dly["ci95_high_%"] <= 5.0)}
            crit.append(row)
        CR = pd.DataFrame(crit).sort_values("test"); CR.to_csv(TAB / "06C_v3f_realistic_criteria.csv", index=False)
        DH = pd.concat([pd.read_csv(f_) for f_ in sorted(TAB.glob("06C_v3f_realistic_heldout_T*_decisions.csv"))], ignore_index=True)
        print(out[out.unit == "recording"].round(3).to_string(index=False)); print(CR.round(3).to_string(index=False))
        print(DH.groupby("plan").agg(override=("choice", lambda c_: float((c_ != "actuated").mean())), wall_median=("decision_wall_s", "median"),
                                     wall_p95=("decision_wall_s", lambda x: float(np.percentile(x, 95)))).round(3))
