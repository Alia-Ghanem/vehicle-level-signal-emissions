"""PressLight-style baseline: training (as run), checkpoint selection on the calibration recordings, and the single held-out run.
Usage: python3 presslight_train_eval.py train | select | heldout       (protocol: protocol_presslight.md, sha256 in protocol_presslight.sha256)"""
import os, sys, time, json
from pathlib import Path
WD = Path(os.environ.get("CS_WORKDIR", ".")).resolve()
sys.path[:0] = [str(WD / "rev/sim"), str(WD / "rev/rl")]
import numpy as np, pandas as pd
import multiprocessing as mp
import presslight_dqn as PL
import p4rev_sim as P
RO = PL.RO
CK = WD / "rev/rl/ckpt"; OUT = WD / "rev/rl/out"

def train():
    BUDGET, CKPT, EPS_END_AT, GAMMA, BUF, BATCH, START, SYNC, NPAR = 300_000, 25_000, 150_000, 0.9, 100_000, 64, 5_000, 1_000, 4
    CK.mkdir(parents=True, exist_ok=True)
    net = PL.QNet(0, lr=1e-3); tgt = PL.QNet(0); tgt.set(net.params()); rng = np.random.default_rng(12345)
    Xs = np.zeros((BUF, PL.N_OBS), np.float32); Xn = np.zeros_like(Xs); A = np.zeros(BUF, np.int64); Rw = np.zeros(BUF); Dn = np.zeros(BUF)
    n_stored = steps = updates = 0; next_ck = CKPT; log = []; t0 = time.time()
    with mp.get_context("fork").Pool(NPAR, maxtasksperchild=40) as pool:
        while steps < BUDGET:
            eps = max(0.05, 1.0 - 0.95 * steps / EPS_END_AT); ps = net.params()
            jobs = [(RO.CAL[int(rng.integers(len(RO.CAL)))], int(100 + rng.integers(1 << 20)), ps, eps, int(rng.integers(1 << 30))) for _ in range(NPAR)]
            res = pool.starmap(PL.episode, jobs, chunksize=1); new = 0; rets = []
            for tr, _, _ in res:
                rets.append(sum(x[2] for x in tr))
                for o, a, r_, o2, d in tr:
                    i = n_stored % BUF; Xs[i], A[i], Rw[i], Xn[i], Dn[i] = o, a, r_, o2, d; n_stored += 1; new += 1
            steps += new; losses = []
            if n_stored >= START:
                for _ in range(new):
                    idx = rng.integers(0, min(n_stored, BUF), BATCH)
                    a_star = np.argmax(net.q(Xn[idx]), 1); qn = tgt.q(Xn[idx])[np.arange(BATCH), a_star]
                    losses.append(net.update(Xs[idx], A[idx], Rw[idx] + GAMMA * (1 - Dn[idx]) * qn)); updates += 1
                    if updates % SYNC == 0: tgt.set(net.params())
            log.append(dict(steps=steps, eps=round(eps, 3), mean_return=float(np.mean(rets)), loss=float(np.mean(losses)) if losses else np.nan, secs=round(time.time() - t0)))
            if steps >= next_ck:
                np.savez(CK / f"ckpt_{next_ck}.npz", *net.params()); next_ck += CKPT
    pd.DataFrame(log).to_csv(WD / "rev/rl/presslight_train_log.csv", index=False)

def load(ck):
    z = np.load(ck); return [z[f"arr_{i}"] for i in range(6)]

def _greedy(sid, seed, ck):
    tr, dec, k = PL.episode(sid, seed, load(ck), 0.0, 0, outputs=True)
    k["seed"] = seed; k["sid"] = sid; k["city"] = sid.split("/")[0]; k["plan"] = "presslight_" + Path(ck).stem
    if len(dec): dec["plan"] = k["plan"].iloc[0]
    return k, dec

def _act(sid, seed):
    k, _ = P.job("actuated", sid, seed); return k, pd.DataFrame()

def run(jobs, fn):
    with mp.get_context("fork").Pool(4, maxtasksperchild=25) as pool:
        return pool.starmap(fn, jobs, chunksize=1)

def select():
    OUT.mkdir(parents=True, exist_ok=True)
    cks = sorted(CK.glob("ckpt_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
    res = run([(s, 0, str(c)) for c in cks for s in RO.CAL], _greedy)
    V = pd.concat([r[0] for r in res], ignore_index=True); V.to_csv(OUT / "presslight_selection_vehicles.csv.gz", index=False)
    ra = run([(s, 0) for s in RO.CAL], _act); A = pd.concat([r[0] for r in ra], ignore_index=True); A.to_csv(OUT / "actuated_calibration_s0_vehicles.csv.gz", index=False)
    # same measure as the selection of SAMP, Advanced-MP and PPO (twin_rollout_realistic_v3.kpis): per recording, mean CO2 and delay of the
    # vehicles in the decision blocks; the actuated reference comes from the same rerun pipeline and seed as the agent
    CH = pd.read_csv(Path("/mnt/project-files/thesis/v3_outputs/tables/06C_v3_twin_mpc_choices.csv")); keys = CH[CH.variant == "ml"][["sid", "block"]].drop_duplicates()
    A = A.assign(plan="actuated")
    k = pd.concat([V, A], ignore_index=True).merge(keys, on=["sid", "block"]).groupby(["sid", "plan"]).agg(co2=("co2_g", "mean"), delay_s=("timeLoss", "mean")).reset_index()
    piv = {m: k.pivot_table(index="sid", columns="plan", values=m) for m in ("co2", "delay_s")}; plans = [p_ for p_ in piv["co2"].columns if p_ != "actuated"]
    co2 = {p_: float((100 * (piv["co2"][p_] / piv["co2"].actuated - 1)).mean()) for p_ in plans}
    dl = {p_: float((100 * (piv["delay_s"][p_] / piv["delay_s"].actuated - 1)).mean()) for p_ in plans}
    ok = [p_ for p_ in plans if dl[p_] <= 0]; chosen = min(ok or plans, key=co2.get)
    sel = {"rule": "delay <= 0 then lowest CO2 (as PPO, SAMP, Advanced-MP); if none qualifies, lowest CO2", "qualified": ok,
           "calibration_co2_mean_diff_vs_actuated_%": co2, "calibration_delay_mean_diff_vs_actuated_%": dl, "chosen": chosen,
           "checkpoint": str(CK / (chosen.replace("presslight_", "") + ".npz")), "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    json.dump(sel, open(OUT / "presslight_selection.json", "w"), indent=1); return sel

def heldout():
    sel = json.load(open(OUT / "presslight_selection.json")); f = OUT / "presslight_heldout_vehicles.csv.gz"
    assert not f.exists(), "held-out run exists: run once only"
    res = run([(s, sd, sel["checkpoint"]) for s in RO.HELD for sd in (0, 1, 2)], _greedy)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(f, index=False)
    pd.concat([r[1] for r in res if len(r[1])], ignore_index=True).to_csv(OUT / "presslight_heldout_decisions.csv.gz", index=False)

if __name__ == "__main__":
    {"train": train, "select": select, "heldout": heldout}[sys.argv[1]]()
