"""Null controller for Paper 4: same closed loop as twin_rollout_realistic_v3.py (same recordings, seeds, actuated base policy,
decision moments = green onsets), but the override is NOT chosen by the twin. At every green onset of phase g the null applies a
hold with probability q (= the share of green onsets of that phase at which the real controller overrode, in the same recording,
test and seed) and draws the hold length from the holds the real controller chose in that cell and phase. Timing is random, count and
length distribution are matched.
Usage: python3 null_controller_run.py check | run <draw> | run_cells <draw> sid1,sid2 (debug)"""
import os, sys, time, uuid
from pathlib import Path
HERE = Path('/mnt/project-files/thesis/notebooks_v3')
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'notebooks_v2'))
import numpy as np, pandas as pd, traci
from joblib import Parallel, delayed
import dtv2_sumo as S
import twin_mpc_v3 as M
import twin_rollout_v3 as RO

OUT = Path('/mnt/project-files/thesis/paper4_xai/null_controller'); TAB = M.TAB
TESTS = ['T1', 'T2', 'T3', 'T4']

def real_decisions(T, s):
    f = TAB / (f'06C_v3f_realistic_heldout_{T}_decisions.csv' if s == 0 else f'06C_v3f_realistic_seedrep_{T}_s{s}_decisions.csv')
    d = pd.read_csv(f); d = d[d.seed == s]; d['over'] = d.choice != 'actuated'
    d['hold'] = pd.to_numeric(d.choice.str.extract(r'hold_(\d+)')[0], errors='coerce')
    return d

def null_run(sid, T, s, draw, q_override=None):
    city = sid.split('/')[0]; par = M.PAR[city]; p = M.prep(sid); v = p['veh']
    d = real_decisions(T, s); d = d[d.sid == sid]
    prm = {}
    for g in (0, 2):
        x = d[d.phase == g]
        prm[g] = (float(x.over.mean()) if len(x) else 0.0, x.hold[x.over].to_numpy())
    if q_override is not None:
        prm = {g: (q_override, prm[g][1]) for g in prm}
    pid, x = M.plan_program(p, RO.A60, p['replay']); mg = S.ped_min_green(p['geom'], p['grp'])
    wd = S.temp_dir('dtnull_'); label = None; dec = []
    try:
        S.write_routes(v, par, wd / 'r.rou.xml'); (wd / 't.add.xml').write_text('<additional>\n' + x + '\n</additional>')
        fcd, tri = wd / 'fcd.xml', wd / 'trip.xml'
        cmd = [S.SUMO_BIN, '-n', str(p['net']), '-r', str(wd / 'r.rou.xml'), '-a', str(wd / 't.add.xml'), '--begin', '0',
               '--end', f"{p['T'] + 600:.0f}", '--step-length', str(S.STEP), '--fcd-output', str(fcd), '--fcd-output.acceleration', 'true',
               '--tripinfo-output', str(tri), '--tripinfo-output.write-unfinished', 'true', '--seed', str(s), '--no-step-log', 'true',
               '--no-warnings', 'true', '--duration-log.disable', 'true', '--time-to-teleport', '300', '--ignore-route-errors', 'true', '--route-steps', '1']
        import dtv3_traci
        label, R = dtv3_traci.start(cmd, [pid], p.get('boundary'))
        rng = np.random.default_rng(abs(hash((sid, T, s, draw))) % (2**32)) if False else np.random.default_rng([draw, s, int(T[1]), int.from_bytes(sid.encode()[-6:], 'big') % (2**31)])
        last = R.trafficlight.getPhase('C'); t_stop = p['T'] + 600
        while R.simulation.getMinExpectedNumber() > 0 and R.simulation.getTime() < t_stop:
            R.simulationStep(); ph = R.trafficlight.getPhase('C')
            if ph == last: continue
            last = ph; t = R.simulation.getTime()
            if ph not in (0, 2) or t < RO.T_START or t > p['T']: continue
            q, pool = prm[ph]; ov = bool(len(pool)) and rng.random() < q
            if ov:
                h = float(rng.choice(pool)); R.trafficlight.setPhaseDuration('C', h)
            dec.append({'sid': sid, 'test': T, 'seed': s, 'draw': draw, 't': t, 'phase': ph, 'over': ov})
        R.close()
        k = S.vehicle_kpis({'fcd': S.read_fcd(fcd), 'trip': S.read_tripinfo(tri)}, v, M.RATES)
        k['seed'] = s; k['sid'] = sid; k['city'] = city; k['test'] = T; k['draw'] = draw
        return k, pd.DataFrame(dec)
    finally:
        try:
            if label: traci.switch(label); traci.close()
        except Exception: pass
        S.clean(wd)

def job(sid, T, s, draw, q=None):
    M.NET_DIR = Path(f'/tmp/dt_mpc_networks_p{os.getpid()}')
    return null_run(sid, T, s, draw, q)

if __name__ == '__main__':
    mode = sys.argv[1]; t0 = time.time()
    if mode == 'check':     # q = 0: the loop must reproduce actuated control exactly
        sid = RO.HELD[0]; k, dec = job(sid, 'T1', 0, 99, 0.0)
        A = pd.read_csv(M.PROC / '06C_v3_twin_mpc_vehicles.csv.gz'); A = A[(A.plan == 'actuated') & (A.seed == 0) & (A.sid == sid)]
        k['vid'] = k.vid.astype(str); A['vid'] = A.vid.astype(str); m = k.merge(A, on=['sid', 'vid'], suffixes=('', '_a'))
        print('vehicles', len(k), 'matched', len(m), 'max |dCO2|', float((m.co2_g - m.co2_g_a).abs().max()), 'max |dtimeLoss|', float((m.timeLoss - m.timeLoss_a).abs().max()), f'{time.time()-t0:.0f}s')
    elif mode == 'run':
        draw = int(sys.argv[2]); jobs = [(s_, T, s, draw) for s_ in RO.HELD for T in TESTS for s in (0, 1, 2)]
        done = OUT / f'null_draw{draw}_vehicles.csv.gz'
        res = Parallel(n_jobs=RO.N_JOBS, verbose=5)(delayed(job)(*j) for j in jobs)
        pd.concat([r[0] for r in res], ignore_index=True).to_csv(done, index=False)
        pd.concat([r[1] for r in res], ignore_index=True).to_csv(OUT / f'null_draw{draw}_decisions.csv', index=False)
        print('done', len(jobs), f'{time.time()-t0:.0f}s')
