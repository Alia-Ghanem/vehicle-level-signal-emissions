"""PressLight-style deep Q-learning baseline (Paper 4 revision, Scientific Reports, 2026-12).
Adapted from PressLight (Wei et al., KDD 2019) to the isolated intersections of this study:
  * decision points and constraints exactly as Max-Pressure / SAMP / PPO here: inside T_START <= t <= T, after the pedestrian
    minimum green, every SLOT = 5 s keep (0) or end (1) the current green; green <= 60 s; yellow 3 s from the actuated program;
  * state (PressLight): per arm, vehicles on the incoming lanes in three segments by distance to the stop line (thirds of the
    lane), vehicles on the outgoing lanes, and whether the arm has the current green; plus elapsed green / 60, minimum green / 60;
  * reward (PressLight): minus the absolute pressure of the intersection, |sum over movements (incoming - outgoing vehicles)| / 20;
  * learner: deep Q-network (MLP 64-64, ReLU), Double DQN target, Huber loss, Adam, replay buffer, target network (numpy only).
The agent never sees an emission; it is the pressure-based learned controller of the literature, not an emission optimiser."""
import os, sys, time, uuid
from pathlib import Path
import numpy as np, pandas as pd, traci
import p4rev_sim as P
RO, M, S = P.RO, P.M, P.S
import twin_maxpressure_v3 as MPV
SLOT, MAX_G = 5.0, 60.0

class Loop:
    def __init__(self, sid, p, seed, outputs=False):
        self.sid, self.p, self.seed = sid, p, seed
        self.pid, x = M.plan_program(p, RO.A60, p["replay"]); self.mg = S.ped_min_green(p["geom"], p["grp"])
        self.wd = S.temp_dir("dtpl_"); self.label = None
        S.write_routes(p["veh"], M.PAR[sid.split("/")[0]], self.wd / "r.rou.xml")
        (self.wd / "t.add.xml").write_text("<additional>\n" + x + "\n</additional>")
        cmd = [S.SUMO_BIN, "-n", str(p["net"]), "-r", str(self.wd / "r.rou.xml"), "-a", str(self.wd / "t.add.xml"), "--begin", "0",
               "--end", f"{p['T'] + 600:.0f}", "--step-length", str(S.STEP), "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true",
               "--duration-log.disable", "true", "--time-to-teleport", "300", "--ignore-route-errors", "true", "--route-steps", "1"]
        if outputs:
            self.fcd, self.tri = self.wd / "fcd.xml", self.wd / "trip.xml"
            cmd += ["--fcd-output", str(self.fcd), "--fcd-output.acceleration", "true", "--tripinfo-output", str(self.tri), "--tripinfo-output.write-unfinished", "true"]
        import dtv3_traci
        self.label, self.R = dtv3_traci.start(cmd, [self.pid], p.get("boundary"))
        R = self.R
        self.mv = MPV.movements(R, self.pid)                       # [group0 movements, group1 movements], each (in_lane, out_lane)
        self.all_mv = [m for g in (0, 1) for m in self.mv[g]]
        self.inl = {a: [f"arm{a}_in_{i}" for i in range(R.edge.getLaneNumber(f"arm{a}_in"))] for a in range(4)}
        outs = sorted({l[0][1] for l in R.trafficlight.getControlledLinks("C") if l}); self.outl = {a: [l for l in outs if l.startswith(f"arm{a}_")] for a in range(4)}
        self.len = {l: R.lane.getLength(l) for a in range(4) for l in self.inl[a]}
        self.last = R.trafficlight.getPhase("C"); self.on = None

    def _step(self):
        R = self.R; R.simulationStep(); ph = R.trafficlight.getPhase("C"); t = R.simulation.getTime()
        if ph != self.last:
            self.last = ph; self.on = None
            if ph in (0, 2) and RO.T_START <= t <= self.p["T"]:
                R.trafficlight.setPhaseDuration("C", MAX_G); self.on = (ph, t, t + self.mg[0 if ph == 0 else 1])

    def advance(self):
        R = self.R
        while R.simulation.getMinExpectedNumber() > 0:
            self._step(); t = R.simulation.getTime()
            if self.on is not None and t + 1e-9 >= self.on[2]: return True
            if self.on is None and t > self.p["T"]: return False
        return False

    def act(self, end):
        if end: self.R.trafficlight.setPhaseDuration("C", 0.0); self.on = None
        else: self.on = (self.on[0], self.on[1], self.R.simulation.getTime() + SLOT)

    def obs(self):
        R = self.R; t = R.simulation.getTime(); g = 0 if self.on[0] == 0 else 1; o = []
        for a in range(4):
            seg = [0.0, 0.0, 0.0]
            for l in self.inl[a]:
                L = self.len[l]
                for vid in R.lane.getLastStepVehicleIDs(l):
                    d = L - R.vehicle.getLanePosition(vid); seg[min(2, int(3 * max(d, 0.0) / max(L, 1e-6)))] += 1
            o += [s_ / 10.0 for s_ in seg]
            o += [sum(R.lane.getLastStepVehicleNumber(l) for l in self.outl[a]) / 10.0, float(self.p["grp"].get(a, -1) == g)]
        o += [(t - self.on[1]) / 60.0, self.mg[g] / 60.0]
        return np.asarray(o, np.float32)

    def reward(self):
        R = self.R; lanes = {l for m in self.all_mv for l in m}; n = {l: R.lane.getLastStepVehicleNumber(l) for l in lanes}
        return -abs(sum(n[i] - n[o] for i, o in self.all_mv)) / 20.0

    def finish(self):
        R = self.R
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < self.p["T"] + 600: R.simulationStep()
        self.close(keep=True)
        k = S.vehicle_kpis({"fcd": S.read_fcd(self.fcd), "trip": S.read_tripinfo(self.tri)}, self.p["veh"], M.RATES); S.clean(self.wd); return k

    def close(self, keep=False):
        try: traci.switch(self.label); traci.close()
        except Exception: pass
        if not keep: S.clean(self.wd)

N_OBS = 4 * 5 + 2

class QNet:
    """MLP 64-64 ReLU -> 2 Q-values, with Adam; numpy only."""
    def __init__(self, seed=0, h=64, lr=1e-3):
        r = np.random.default_rng(seed); dims = [N_OBS, h, h, 2]
        self.W = [r.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1])) for i in range(3)]; self.b = [np.zeros(dims[i + 1]) for i in range(3)]
        self.lr = lr; self.m = [np.zeros_like(w) for w in self.W + self.b]; self.v = [np.zeros_like(w) for w in self.W + self.b]; self.t = 0
    def params(self): return [w.copy() for w in self.W] + [b.copy() for b in self.b]
    def set(self, ps): self.W = [p.copy() for p in ps[:3]]; self.b = [p.copy() for p in ps[3:]]
    def q(self, x):
        h = x
        for i in range(2): h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
        return h @ self.W[2] + self.b[2]
    def update(self, x, a, y):
        hs = [x]; h = x
        for i in range(2): h = np.maximum(h @ self.W[i] + self.b[i], 0.0); hs.append(h)
        q = h @ self.W[2] + self.b[2]; e = q[np.arange(len(a)), a] - y
        gq = np.zeros_like(q); gq[np.arange(len(a)), a] = np.clip(e, -1.0, 1.0) / len(a)     # Huber loss gradient
        gW, gb = [None] * 3, [None] * 3; g = gq
        for i in (2, 1, 0):
            gW[i] = hs[i].T @ g; gb[i] = g.sum(0)
            if i: g = (g @ self.W[i].T) * (hs[i] > 0)
        self.t += 1; grads = gW + gb; ps = self.W + self.b
        for j, (p_, g_) in enumerate(zip(ps, grads)):
            g_ = np.clip(g_, -10, 10); self.m[j] = 0.9 * self.m[j] + 0.1 * g_; self.v[j] = 0.999 * self.v[j] + 0.001 * g_ ** 2
            p_ -= self.lr * (self.m[j] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[j] / (1 - 0.999 ** self.t)) + 1e-8)
        return float(np.mean(np.abs(e)))

def episode(sid, seed, params, eps, rng_seed, outputs=False):
    """One closed-loop run with an epsilon-greedy policy (eps = 0: greedy). Returns transitions, decisions and, if outputs, vehicle KPIs."""
    M.NET_DIR = Path(f"/tmp/p4rev_net_p{os.getpid()}"); p = P.prep(sid); net = QNet(); net.set(params); r = np.random.default_rng(rng_seed)
    L = Loop(sid, p, seed, outputs=outputs); tr, dec = [], []
    try:
        alive = L.advance()
        while alive:
            o = L.obs(); a = int(r.integers(2)) if r.random() < eps else int(np.argmax(net.q(o[None])[0]))
            dec.append({"sid": sid, "seed": seed, "t": L.R.simulation.getTime(), "green_s": L.R.simulation.getTime() - L.on[1], "end": a})
            L.act(a == 1); alive = L.advance(); rew = L.reward()
            tr.append((o, a, rew, L.obs() if alive else np.zeros(N_OBS, np.float32), float(not alive)))
        k = L.finish() if outputs else None
        if not outputs: L.close()
    except Exception:
        L.close(); raise
    return tr, pd.DataFrame(dec), k
