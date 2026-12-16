"""
twin_rl_v3.py: deep reinforcement-learning signal control (PPO) as an external baseline for the rollout twin controller (06C_v3g).

Why: the rollout controller plans online inside the digital twin. The usual AI alternative in the literature is a
model-free deep-RL policy trained in simulation. A fair comparison gives the RL agent the same recordings for training
(the 16 calibration recordings; never the held-out ones), the same signal constraints and, in one variant, the same
imperfect upstream information as the robust rollout controller.
Agent (Proximal Policy Optimization, Schulman et al. 2017, stable-baselines3; reward = the evaluation's CO2 model):
  * control window and constraints as Max-Pressure (twin_maxpressure_v3.py): inside T_START <= t <= T, after the
    pedestrian minimum green, every SLOT = 5 s the agent chooses keep green (0) or end green (1); the green never exceeds
    60 s; yellow 3 s from the actuated program; outside the window the actuated base policy runs;
  * observation (per arm 0-3): vehicles and halting vehicles on the incoming lanes (/20), whether the arm has the current
    green; plus elapsed green / 60 and minimum green / 60; variant "info" adds, per arm, the number of upstream vehicles
    reported to enter in the next 0-20, 20-40, 40-60 s, with the report's entry times perturbed by N(0, 5 s) (the noisy
    look-ahead of test T1, j5u; movements are not needed by this observation);
  * reward = -(NeuralMOVES CO2 in g of every vehicle in the network during the step) / 100, the objective of the
    rollout controller (which in addition has a delay guard);
  * training: random calibration recording and random SUMO seed (>= 100, never an evaluation seed) per episode,
    an episode ends at t = T; MLP 64-64, SB3 PPO defaults (lr 3e-4, n_steps 512 per env x 4 envs, batch 64, 10 epochs,
    gamma 0.99), observation and reward normalisation (VecNormalize).
Protocol (written 2026-10-10 about 15:20 UTC, budget raised from 150,000 to 300,000 at 15:21 UTC, both before any
training run, which started at 15:23:36 UTC; this line corrected at 15:40 UTC because the first version gave a wrong clock time):
  * training budget fixed in advance: 300,000 decisions per variant (local, info; about 1,700 episodes, i.e. each
    calibration recording replayed about 100 times with new driver noise), checkpoints every 25,000;
  * checkpoint selection on the calibration (training) recordings only, evaluation seed 0, with the rule of the rollout
    controller: among checkpoints with mean paired delay difference vs actuated <= 0, the lowest mean paired CO2
    difference vs actuated (decision blocks); if none qualifies, the lowest CO2;
  * held-out: the selected checkpoint of each variant, deterministic policy, 39 held-out recordings, seeds 0, 1, 2, run
    once and reported whatever the result (tables/06C_v3g_rl_*).
Usage: python3 twin_rl_v3.py speed | train VARIANT | select VARIANT | heldout VARIANT     (VARIANT = local | info)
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

import dtv2_core as C
import twin_rollout_realistic_v3 as RR

RO = RR.RO; M = RO.M; S = RO.S
PROC, TAB = RO.PROC, RO.TAB
MODEL_DIR = C.OUT_DIR / "models" / "06C_v3g_rl"
SLOT, MAX_G, SIGMA = 5.0, 60.0, 5.0
BUDGET, CKPT_EVERY, N_ENVS = int(os.environ.get("DT_RL_BUDGET", 300_000)), 25_000, 4
MODEL_DIR = Path(os.environ.get("DT_RL_MODEL_DIR", MODEL_DIR))


class Loop:
    """One closed-loop SUMO run of a recording; the agent acts at the decision points (keep / end the current green)."""

    def __init__(self, sid, p, seed, info, outputs=False):
        self.sid, self.p, self.seed, self.info = sid, p, seed, info
        self.pid, x = M.plan_program(p, RO.A60, p["replay"])
        self.mg = S.ped_min_green(p["geom"], p["grp"])
        self.wd = S.temp_dir("dtrl_"); self.label = None
        S.write_routes(p["veh"], M.PAR[sid.split("/")[0]], self.wd / "r.rou.xml")
        (self.wd / "t.add.xml").write_text("<additional>\n" + x + "\n</additional>")
        cmd = [S.SUMO_BIN, "-n", str(p["net"]), "-r", str(self.wd / "r.rou.xml"), "-a", str(self.wd / "t.add.xml"), "--begin", "0",
               "--end", f"{p['T'] + 600:.0f}", "--step-length", str(S.STEP), "--seed", str(seed),
               "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true",
               "--time-to-teleport", "300", "--ignore-route-errors", "true", "--route-steps", "1"]
        if outputs:
            self.fcd, self.tri = self.wd / "fcd.xml", self.wd / "trip.xml"
            cmd += ["--fcd-output", str(self.fcd), "--fcd-output.acceleration", "true", "--tripinfo-output", str(self.tri),
                    "--tripinfo-output.write-unfinished", "true"]
        import dtv3_traci
        self.label, self.R = dtv3_traci.start(cmd, [self.pid], p.get("boundary"))
        self.lanes = {a: [f"arm{a}_in_{i}" for i in range(self.R.edge.getLaneNumber(f"arm{a}_in"))] for a in range(4)}
        self.cls = dict(zip(p["veh"].vid.astype(str), p["veh"].cls))
        self.dep = p["veh"].depart.to_numpy(); self.arm = p["veh"].arm_in.to_numpy()
        self.last = self.R.trafficlight.getPhase("C"); self.on = None; self.co2 = 0.0

    def _step(self):
        R = self.R; R.simulationStep()
        for vid in R.simulation.getDepartedIDList():
            R.vehicle.subscribe(vid, [tc.VAR_SPEED, tc.VAR_ACCELERATION])
        res = R.vehicle.getAllSubscriptionResults()
        if res:
            by = {}
            for vid, d in res.items():
                by.setdefault(self.cls.get(vid, "car"), []).append((d[tc.VAR_SPEED], d[tc.VAR_ACCELERATION]))
            for c, va in by.items():
                va = np.asarray(va)
                self.co2 += float(C.nm_co2_gps(c if c in C.VSP_COEF else "car", va[:, 0], va[:, 1]).sum()) * S.STEP
        ph = R.trafficlight.getPhase("C"); t = R.simulation.getTime()
        if ph != self.last:
            self.last = ph; self.on = None
            if ph in (0, 2) and RO.T_START <= t <= self.p["T"]:
                R.trafficlight.setPhaseDuration("C", MAX_G)
                self.on = (ph, t, t + self.mg[0 if ph == 0 else 1])

    def advance(self):
        """Simulate to the next decision point; False when the control window is over (or the simulation ended)."""
        R = self.R
        while R.simulation.getMinExpectedNumber() > 0:
            self._step(); t = R.simulation.getTime()
            if self.on is not None and t + 1e-9 >= self.on[2]:
                return True
            if self.on is None and t > self.p["T"]:
                return False
        return False

    def act(self, end):
        if end:
            self.R.trafficlight.setPhaseDuration("C", 0.0); self.on = None
        else:
            self.on = (self.on[0], self.on[1], self.R.simulation.getTime() + SLOT)

    def obs(self):
        R = self.R; t = R.simulation.getTime(); g = 0 if self.on[0] == 0 else 1
        o = []
        for a in range(4):
            o += [sum(R.lane.getLastStepVehicleNumber(l) for l in self.lanes[a]) / 20.0,
                  sum(R.lane.getLastStepHaltingNumber(l) for l in self.lanes[a]) / 20.0, float(self.p["grp"].get(a, -1) == g)]
        o += [(t - self.on[1]) / 60.0, self.mg[g] / 60.0]
        if self.info:
            r = np.random.default_rng(int(t * 10) + 7919 * self.seed + 31)
            k = (self.dep >= t) & (self.dep < t + 60.0)
            te = self.dep[k] + r.normal(0, SIGMA, k.sum()) - t; arm = self.arm[k]
            for a in range(4):
                o += [float(((arm == a) & (te >= lo) & (te < lo + 20)).sum()) / 10.0 for lo in (0.0, 20.0, 40.0)]
        return np.asarray(o, np.float32)

    def finish(self):
        """Run to the end under actuated control (evaluation) and return the vehicle KPIs."""
        R = self.R
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < self.p["T"] + 600:
            R.simulationStep()
        self.close(keep=True)
        k = S.vehicle_kpis({"fcd": S.read_fcd(self.fcd), "trip": S.read_tripinfo(self.tri)}, self.p["veh"], M.RATES)
        S.clean(self.wd)
        return k

    def close(self, keep=False):
        try:
            traci.switch(self.label); traci.close()
        except Exception:
            pass
        if not keep:
            S.clean(self.wd)


def make_env(info, rank):
    import gymnasium as gym

    class Env(gym.Env):
        def __init__(self):
            n = 14 + (12 if info else 0)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
            self.action_space = gym.spaces.Discrete(2)
            self.rng = np.random.default_rng(1000 + rank); self.loop = None; self.cache = {}
            M.NET_DIR = Path(f"/tmp/dt_rl_networks_p{os.getpid()}")

        def reset(self, seed=None, options=None):
            if self.loop is not None:
                self.loop.close()
            while True:
                sid = RO.CAL[int(self.rng.integers(len(RO.CAL)))]
                if sid not in self.cache:
                    self.cache[sid] = M.prep(sid)
                self.loop = Loop(sid, self.cache[sid], int(100 + self.rng.integers(1 << 20)), info)
                if self.loop.advance():
                    self.loop.co2 = 0.0
                    return self.loop.obs(), {}
                self.loop.close()

        def step(self, action):
            self.loop.act(int(action) == 1)
            alive = self.loop.advance()
            r = -self.loop.co2 / 100.0; self.loop.co2 = 0.0
            if not alive:
                return np.zeros(self.observation_space.shape, np.float32), r, True, False, {}
            return self.loop.obs(), r, False, False, {}

        def close(self):
            if self.loop is not None:
                self.loop.close()

    return Env


def run_policy(sid, seed, info, ckpt):
    """Closed-loop evaluation of a saved checkpoint (deterministic actions); returns (vehicle KPIs, decisions)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    M.NET_DIR = Path(f"/tmp/dt_mpc_networks_p{os.getpid()}")
    model = PPO.load(str(ckpt) + ".zip", device="cpu")
    vn = VecNormalize.load(str(ckpt) + "_vecnorm.pkl", DummyVecEnv([make_env(info, 0)])); vn.training = False
    p = M.prep(sid); L = Loop(sid, p, seed, info, outputs=True); dec = []
    try:
        while L.advance():
            o = L.obs(); a, _ = model.predict(vn.normalize_obs(o[None]), deterministic=True); a = int(a[0])
            dec.append({"sid": sid, "seed": seed, "t": L.R.simulation.getTime(), "green_s": L.R.simulation.getTime() - L.on[1], "end": a})
            L.act(a == 1)
        k = L.finish()
    except Exception:
        L.close(); raise
    k["seed"] = seed; k["sid"] = sid; k["city"] = sid.split("/")[0]
    return k, pd.DataFrame(dec)


def evaluate(variant, ckpts, sids, seeds, out):
    from joblib import Parallel, delayed
    jobs = [(s_, sd, variant == "info", c) for c in ckpts for s_ in sids for sd in seeds]
    res = Parallel(n_jobs=RO.N_JOBS)(delayed(run_policy)(*j) for j in jobs)
    V, D = [], []
    for (s_, sd, _, c), (k, d) in zip(jobs, res):
        tagp = f"ppo_{variant}_{Path(c).name}"; k["plan"] = tagp; d["plan"] = tagp; V.append(k); D.append(d)
    pd.concat(V, ignore_index=True).to_csv(PROC / f"06C_v3g_rl_{out}_vehicles.csv.gz", index=False)
    pd.concat(D, ignore_index=True).to_csv(TAB / f"06C_v3g_rl_{out}_decisions.csv", index=False)


if __name__ == "__main__":
    mode, variant = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "local")
    assert variant in ("local", "info"); t0 = time.time(); info = variant == "info"
    if mode == "speed":                                      # one training episode per variant
        for inf in (False, True):
            E = make_env(inf, 0)(); o, _ = E.reset(); n = 0; done = False; R_ = 0.0; t1 = time.time()
            while not done:
                o, r, done, _, _ = E.step(int(np.random.rand() < 0.2)); n += 1; R_ += r
            print(f"info={inf}: {n} decisions, return {R_:.1f}, {time.time() - t1:.1f}s, obs {o.shape}"); E.close()
    if mode == "train":
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
        d = MODEL_DIR / variant; d.mkdir(parents=True, exist_ok=True)
        venv = VecNormalize(SubprocVecEnv([make_env(info, i) for i in range(N_ENVS)]), norm_obs=True, norm_reward=True, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=0.99, seed=0,
                    policy_kwargs=dict(net_arch=[64, 64]), device="cpu", verbose=0)
        cb = CheckpointCallback(save_freq=CKPT_EVERY // N_ENVS, save_path=str(d), name_prefix="ckpt", save_vecnormalize=True)
        model.learn(total_timesteps=BUDGET, callback=cb, progress_bar=False)
        model.save(str(d / "final")); venv.save(str(d / "final_vecnorm.pkl")); venv.close()
        print(f"trained {variant}: {time.time() - t0:.0f}s", flush=True)
    if mode == "select":
        d = MODEL_DIR / variant
        ckpts = sorted({str(f_).replace(".zip", "") for f_ in d.glob("ckpt_*_steps.zip")}, key=lambda s_: int(s_.split("_")[-2]))
        for c in ckpts:                                          # SB3 names the statistics ckpt_vecnormalize_<n>_steps.pkl
            n = c.split("_")[-2]; src = d / f"ckpt_vecnormalize_{n}_steps.pkl"
            if src.exists() and not Path(c + "_vecnorm.pkl").exists():
                Path(c + "_vecnorm.pkl").write_bytes(src.read_bytes())
        evaluate(variant, ckpts, RO.CAL, [0], f"{variant}_selection")
        V = pd.read_csv(PROC / f"06C_v3g_rl_{variant}_selection_vehicles.csv.gz"); k = RR.kpis(V, [0]); k = k[k.sid.isin(RO.CAL)]
        plans = sorted(set(k.plan) - {"actuated"})
        piv = {m: k.pivot_table(index="sid", columns="plan", values=m) for m in ("co2", "delay_s")}
        co2 = {p_: float((100 * (piv["co2"][p_] / piv["co2"].actuated - 1)).mean()) for p_ in plans}
        dl = {p_: float((100 * (piv["delay_s"][p_] / piv["delay_s"].actuated - 1)).mean()) for p_ in plans}
        ok = [p_ for p_ in plans if dl[p_] <= 0]; chosen = min(ok or plans, key=co2.get)
        sel = {"rule": "among checkpoints with mean paired delay difference vs actuated <= 0 on the calibration (training) recordings, the "
                       "lowest mean paired CO2 difference vs actuated (decision blocks, seed 0); if none qualifies, the lowest CO2",
               "calibration_co2_mean_diff_vs_actuated_%": co2, "calibration_delay_mean_diff_vs_actuated_%": dl, "chosen": chosen,
               "checkpoint": str(d / chosen.replace(f"ppo_{variant}_", "")), "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
        json.dump(sel, open(TAB / f"06C_v3g_rl_{variant}_selection.json", "w"), indent=1); print(json.dumps(sel, indent=1))
    if mode == "heldout":
        sel = json.load(open(TAB / f"06C_v3g_rl_{variant}_selection.json"))
        assert not (PROC / f"06C_v3g_rl_{variant}_heldout_vehicles.csv.gz").exists(), "held-out run exists: run once only"
        evaluate(variant, [sel["checkpoint"]], RO.HELD, [0, 1, 2], f"{variant}_heldout")
        print(f"held-out {variant}: {time.time() - t0:.0f}s")
