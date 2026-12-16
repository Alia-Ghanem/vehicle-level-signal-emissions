"""
twin_rl_long_v3.py: the PPO baseline of twin_rl_v3.py trained three times longer (06C_v3l).

Why: with the fixed budget of twin_rl_v3.py (300,000 decisions) PPO stayed worse than actuated control even on its own
training recordings, so the paper could only call it a budget-limited baseline. This run tests whether the budget is
the reason.
Protocol (written 2026-10-10 about 21:40 UTC, before any training run of this script):
  * variant "info" only (the observation with the same noisy upstream look-ahead as test T1, i.e. the fairest comparison
    with the rollout controller); everything as in twin_rl_v3.py (environment, observation, reward, SB3 PPO defaults,
    MLP 64-64, 4 environments, seed 0, training recordings = the 16 calibration recordings, SUMO seeds >= 100) except
  * training budget 900,000 decisions (3 x 300,000), checkpoints every 50,000;
  * checkpoint selection with the rule of twin_rl_v3.py on the calibration recordings only, evaluation seed 0;
  * held-out: the selected checkpoint, deterministic policy, 39 held-out recordings, seeds 0, 1, 2, run once and reported
    whatever the result.
Usage: python3 twin_rl_long_v3.py train | select | heldout
Writes models/06C_v3l_rl_long/info/, tables/06C_v3l_rl_long_selection.json, processed/06C_v3l_rl_long_{selection,heldout}_vehicles.csv.gz,
tables/06C_v3l_rl_long_{selection,heldout}_decisions.csv
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DT_RL_BUDGET", "900000")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "notebooks_v2"))
import pandas as pd

import twin_rl_v3 as B

RR, RO, PROC, TAB = B.RR, B.RO, B.PROC, B.TAB
BUDGET, CKPT_EVERY, VARIANT = 900_000, 50_000, "info"
D = B.C.OUT_DIR / "models" / "06C_v3l_rl_long" / VARIANT
TAG = "06C_v3l_rl_long"


def evaluate(ckpts, sids, seeds, out):
    from joblib import Parallel, delayed
    jobs = [(s_, sd, True, c) for c in ckpts for s_ in sids for sd in seeds]
    res = Parallel(n_jobs=RO.N_JOBS)(delayed(B.run_policy)(*j) for j in jobs)
    V, Dd = [], []
    for (s_, sd, _, c), (k, d) in zip(jobs, res):
        tagp = f"ppo_long_{Path(c).name}"; k["plan"] = tagp; d["plan"] = tagp; V.append(k); Dd.append(d)
    pd.concat(V, ignore_index=True).to_csv(PROC / f"{TAG}_{out}_vehicles.csv.gz", index=False)
    pd.concat(Dd, ignore_index=True).to_csv(TAB / f"{TAG}_{out}_decisions.csv", index=False)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "train":
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
        D.mkdir(parents=True, exist_ok=True)
        assert not list(D.glob("ckpt_*")), "training exists: run once only"
        venv = VecNormalize(SubprocVecEnv([B.make_env(True, i) for i in range(B.N_ENVS)]), norm_obs=True, norm_reward=True, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=0.99, seed=0,
                    policy_kwargs=dict(net_arch=[64, 64]), device="cpu", verbose=0)
        cb = CheckpointCallback(save_freq=CKPT_EVERY // B.N_ENVS, save_path=str(D), name_prefix="ckpt", save_vecnormalize=True)
        model.learn(total_timesteps=BUDGET, callback=cb, progress_bar=False)
        model.save(str(D / "final")); venv.save(str(D / "final_vecnorm.pkl")); venv.close()
        print(f"trained: {time.time() - t0:.0f}s", flush=True)
    if mode == "select":
        ckpts = sorted({str(f_).replace(".zip", "") for f_ in D.glob("ckpt_*_steps.zip")}, key=lambda s_: int(s_.split("_")[-2]))
        for c in ckpts:
            n = c.split("_")[-2]; src = D / f"ckpt_vecnormalize_{n}_steps.pkl"
            if src.exists() and not Path(c + "_vecnorm.pkl").exists():
                Path(c + "_vecnorm.pkl").write_bytes(src.read_bytes())
        evaluate(ckpts, RO.CAL, [0], "selection")
        V = pd.read_csv(PROC / f"{TAG}_selection_vehicles.csv.gz"); k = RR.kpis(V, [0]); k = k[k.sid.isin(RO.CAL)]
        plans = sorted(set(k.plan) - {"actuated"})
        piv = {m: k.pivot_table(index="sid", columns="plan", values=m) for m in ("co2", "delay_s")}
        co2 = {p_: float((100 * (piv["co2"][p_] / piv["co2"].actuated - 1)).mean()) for p_ in plans}
        dl = {p_: float((100 * (piv["delay_s"][p_] / piv["delay_s"].actuated - 1)).mean()) for p_ in plans}
        ok = [p_ for p_ in plans if dl[p_] <= 0]; chosen = min(ok or plans, key=co2.get)
        sel = {"rule": "as twin_rl_v3.py: among checkpoints with mean paired delay difference vs actuated <= 0 on the calibration (training) "
                       "recordings, the lowest mean paired CO2 difference vs actuated (decision blocks, seed 0); if none qualifies, the lowest CO2",
               "budget": BUDGET, "calibration_co2_mean_diff_vs_actuated_%": co2, "calibration_delay_mean_diff_vs_actuated_%": dl,
               "chosen": chosen, "checkpoint": str(D / chosen.replace("ppo_long_", "")),
               "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
        json.dump(sel, open(TAB / f"{TAG}_selection.json", "w"), indent=1); print(json.dumps(sel, indent=1))
    if mode == "heldout":
        sel = json.load(open(TAB / f"{TAG}_selection.json"))
        assert not (PROC / f"{TAG}_heldout_vehicles.csv.gz").exists(), "held-out run exists: run once only"
        evaluate([sel["checkpoint"]], RO.HELD, [0, 1, 2], "heldout")
        print(f"held-out: {time.time() - t0:.0f}s")
