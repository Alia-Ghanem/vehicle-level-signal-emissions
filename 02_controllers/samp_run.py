"""Stop-avoiding Max-Pressure (SAMP), protocol_xai_v4_new_controller_and_model.md (sha256 in the .sha256 file next to it).
Same closed loop as notebooks_v3/twin_maxpressure_v3.py; the pressure of the group on green counts vehicles that a cut of the green would
force to stop (within D m of the stop line, faster than 3 m/s) with weight w. w = 1 is Max-Pressure.
Usage: python3 samp_run.py check | calibration | select | heldout"""
import json, os, sys, time, uuid
from pathlib import Path
sys.path.insert(0, '/mnt/project-files/thesis/notebooks_v3'); sys.path.insert(0, '/mnt/project-files/thesis/notebooks_v2')
import numpy as np, pandas as pd, traci
from joblib import Parallel, delayed
import twin_rollout_realistic_v3 as RR
import twin_maxpressure_v3 as MPV
RO = RR.RO; M = RO.M; S = RO.S
OUT = Path('/mnt/project-files/thesis/paper4_xai/new_controller'); MAX_G = 60.0; SLOT = 10.0; V_MIN = 3.0
GRID = [(2.0, 40.0), (2.0, 80.0), (3.0, 40.0), (3.0, 80.0)]
def tag(w, D): return f'samp_w{int(w)}_d{int(D)}'

def counts(R, mv, D):
    lanes = {l for m in mv for l in m}; n = {l: R.lane.getLastStepVehicleNumber(l) for l in lanes}
    a = {}
    for i, _ in mv:
        if i in a: continue
        L = R.lane.getLength(i); c = 0
        for vid in R.lane.getLastStepVehicleIDs(i):
            if L - R.vehicle.getLanePosition(vid) <= D and R.vehicle.getSpeed(vid) >= V_MIN: c += 1
        a[i] = c
    return n, a

def pressure(R, mv, w, D, protect):
    n, a = counts(R, mv, D) if protect else (None, None)
    if not protect:
        lanes = {l for m in mv for l in m}; n = {l: R.lane.getLastStepVehicleNumber(l) for l in lanes}
        return float(sum(n[i] - n[o] for i, o in mv))
    return float(sum(n[i] + (w - 1.0) * a[i] - n[o] for i, o in mv))

def closed_loop(sid, p, seed, w, D, control=True):
    city = sid.split('/')[0]; par = M.PAR[city]; v = p['veh']
    pid, x = M.plan_program(p, RO.A60, p['replay']); mg = S.ped_min_green(p['geom'], p['grp'])
    wd = S.temp_dir('dtsamp_'); label = uuid.uuid4().hex; dec = []
    try:
        S.write_routes(v, par, wd / 'r.rou.xml'); (wd / 't.add.xml').write_text('<additional>\n' + x + '\n</additional>')
        fcd, tri = wd / 'fcd.xml', wd / 'trip.xml'
        cmd = [S.SUMO_BIN, '-n', str(p['net']), '-r', str(wd / 'r.rou.xml'), '-a', str(wd / 't.add.xml'), '--begin', '0', '--end', f"{p['T'] + 600:.0f}",
               '--step-length', str(S.STEP), '--fcd-output', str(fcd), '--fcd-output.acceleration', 'true', '--tripinfo-output', str(tri), '--tripinfo-output.write-unfinished', 'true',
               '--seed', str(seed), '--no-step-log', 'true', '--no-warnings', 'true', '--duration-log.disable', 'true', '--time-to-teleport', '300', '--ignore-route-errors', 'true',
               '--route-steps', '1', '--save-state.rng', 'true']
        import dtv3_traci
        label, R = dtv3_traci.start(cmd, [pid], p.get('boundary'))
        mv = MPV.movements(R, pid); last = R.trafficlight.getPhase('C'); t_stop = p['T'] + 600; on = None
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < t_stop:
            R.simulationStep(); ph = R.trafficlight.getPhase('C'); t = R.simulation.getTime()
            if ph != last:
                last = ph; on = None
                if control and ph in (0, 2) and RO.T_START <= t <= p['T']:
                    g = 0 if ph == 0 else 1; R.trafficlight.setPhaseDuration('C', MAX_G); on = (ph, t, t + mg[g])
                continue
            if on is None or t + 1e-9 < on[2]: continue
            g = 0 if on[0] == 0 else 1
            pc, po = pressure(R, mv[g], w, D, True), pressure(R, mv[1 - g], w, D, False); end = po > pc
            dec.append({'sid': sid, 'seed': seed, 't': t, 'phase': on[0], 'green_s': t - on[1], 'p_current': pc, 'p_other': po, 'end': end})
            if end: R.trafficlight.setPhaseDuration('C', 0.0); on = None
            else: on = (on[0], on[1], t + SLOT)
        R.close()
        k = S.vehicle_kpis({'fcd': S.read_fcd(fcd), 'trip': S.read_tripinfo(tri)}, v, M.RATES)
        k['seed'] = seed; k['sid'] = sid; k['city'] = city; k['plan'] = tag(w, D) if control else 'samp_base_check'
        d = pd.DataFrame(dec); d['plan'] = k['plan'].iloc[0] if len(k) else ''
        return k, d
    finally:
        try: traci.switch(label); traci.close()
        except Exception: pass
        S.clean(wd)

def job(sid, seed, w, D, control=True):
    M.NET_DIR = Path(f'/tmp/dt_samp_networks_p{os.getpid()}'); return closed_loop(sid, M.prep(sid), seed, w, D, control)

def run_jobs(jobs, out):
    res = Parallel(n_jobs=RO.N_JOBS, verbose=5)(delayed(job)(*j) for j in jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / f'samp_{out}_vehicles.csv.gz', index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(OUT / f'samp_{out}_decisions.csv', index=False)

if __name__ == '__main__':
    mode = sys.argv[1]; t0 = time.time()
    if mode == 'check':
        sid = RO.CAL[0]
        k1, _ = job(sid, 0, 1.0, 40.0)    # w = 1: must equal Max-Pressure (slot 10, count)
        V = pd.read_csv(RO.PROC / '06C_v3g_maxpressure_calibration_vehicles.csv.gz'); ref = V[(V.sid == sid) & (V.plan == 'maxpressure_s10_count') & (V.seed == 0)]
        print('w=1 SAMP CO2', round(k1.co2_g.sum(), 3), 'Max-Pressure CO2', round(ref.co2_g.sum(), 3), 'vehicles', len(k1), len(ref), f'{time.time()-t0:.0f}s')
        k2, d = job(sid, 0, 3.0, 80.0); print('w=3 D=80 CO2', round(k2.co2_g.sum(), 3), 'decisions', len(d), 'ends', int(d.end.sum()))
        sys.exit(0)
    if mode == 'calibration':
        run_jobs([(s_, 0, w, D) for s_ in RO.CAL for w, D in GRID], 'calibration')
    if mode in ('calibration', 'select'):
        V = pd.read_csv(OUT / 'samp_calibration_vehicles.csv.gz'); k = RR.kpis(V, [0]); k = k[k.sid.isin(RO.CAL)]
        piv = {m: k.pivot_table(index='sid', columns='plan', values=m) for m in ('co2', 'delay_s')}; plans = [tag(*g) for g in GRID]
        co2 = {p_: float((100 * (piv['co2'][p_] / piv['co2'].actuated - 1)).mean()) for p_ in plans}
        dl = {p_: float((100 * (piv['delay_s'][p_] / piv['delay_s'].actuated - 1)).mean()) for p_ in plans}
        ok = [p_ for p_ in plans if dl[p_] <= 0]; chosen = min(ok or plans, key=co2.get); w, D = [g for g in GRID if tag(*g) == chosen][0]
        sel = {'rule': 'delay <= 0 then lowest CO2 (as Max-Pressure)', 'calibration_co2_mean_diff_vs_actuated_%': co2, 'calibration_delay_mean_diff_vs_actuated_%': dl, 'chosen': chosen, 'w': w, 'D_m': D,
               'slot_s': SLOT, 'max_green_s': MAX_G, 'written_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
        json.dump(sel, open(OUT / 'samp_selection.json', 'w'), indent=1); print(json.dumps(sel, indent=1))
    if mode == 'heldout':
        sel = json.load(open(OUT / 'samp_selection.json')); assert not (OUT / 'samp_heldout_vehicles.csv.gz').exists(), 'run once only'
        run_jobs([(s_, sd, sel['w'], sel['D_m']) for s_ in RO.HELD for sd in (0, 1, 2)], 'heldout'); print(f'held-out done {time.time()-t0:.0f}s')
