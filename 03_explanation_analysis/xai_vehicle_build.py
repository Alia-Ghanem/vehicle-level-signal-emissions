"""Vehicle-level paired dataset of protocol_xai_v2_vehicle_level.md."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'; TAB = R/'v3_outputs/tables'
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
cols = ['sid', 'city', 'vid', 'seed', 'depart', 'arrival', 'co2_g', 'timeLoss', 'stopped_s', 'mean_speed', 'arm_in', 'cls', 'block']
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=cols+['plan']); A = A[A.plan == 'actuated'].drop(columns='plan')
held = pd.read_csv(PROC/'06C_v3f_realistic_heldout_T1_vehicles.csv.gz', usecols=['sid']).sid.unique()
A = A[A.sid.isin(held)].reset_index(drop=True)   # actuated partners and baselines: all vehicles of the run; the analysed set is defined by the controller run's decision blocks
# leave-seed-out baseline per vehicle
A['stop'] = (A.stopped_s > 0).astype(float)
base = {}
for s in [0, 1, 2]:
    o = A[A.seed != s].groupby(['sid', 'vid']).agg(b_stop=('stop', 'mean'), b_stopped_s=('stopped_s', 'mean'), b_timeloss=('timeLoss', 'mean'), b_speed=('mean_speed', 'mean'))
    base[s] = o
out = []
for T in ['T1', 'T2', 'T3', 'T4']:
    D = {0: pd.read_csv(TAB/f'06C_v3f_realistic_heldout_{T}_decisions.csv'),
         1: pd.read_csv(TAB/f'06C_v3f_realistic_seedrep_{T}_s1_decisions.csv'), 2: pd.read_csv(TAB/f'06C_v3f_realistic_seedrep_{T}_s2_decisions.csv')}
    for s, f in [(0, f'06C_v3f_realistic_heldout_{T}_vehicles.csv.gz'), (1, f'06C_v3f_realistic_seedrep_{T}_s1_vehicles.csv.gz'), (2, f'06C_v3f_realistic_seedrep_{T}_s2_vehicles.csv.gz')]:
        V = pd.read_csv(PROC/f, usecols=cols); V = V[V.seed == s].merge(keys, on=['sid', 'block'])
        a = A[A.seed == s]
        m = V.merge(a, on=['sid', 'vid'], suffixes=('', '_a'))
        assert len(m) == len(V), (T, s, len(m), len(V))   # every controller vehicle has an actuated partner
        m['dco2'] = m.co2_g-m.co2_g_a; m['ddelay'] = m.timeLoss-m.timeLoss_a; m['dstop'] = m.stopped_s-m.stopped_s_a
        m = m.join(base[s], on=['sid', 'vid']); m['test'] = T; m['cell_seed'] = s
        # mechanism: hold window of an override overlapping the vehicle's presence
        d = D[s]; d = d[d.seed == s].copy(); d['hold'] = pd.to_numeric(d.choice.str.extract(r'hold_(\d+)')[0], errors='coerce')
        d = d[d.hold.notna()]
        act = np.zeros(len(m), bool)
        for sid, g in d.groupby('sid'):
            idx = np.where(m.sid.values == sid)[0]; dep = m.depart.values[idx]; arr = m.arrival.values[idx]; hit = np.zeros(len(idx), bool)
            for t, h in zip(g.t.values, g.hold.values): hit |= (dep < t+h) & (arr > t)
            act[idx] = hit
        m['hold_active'] = act
        out.append(m[['sid', 'city', 'vid', 'test', 'cell_seed', 'depart', 'arrival', 'arm_in', 'cls', 'co2_g_a', 'timeLoss_a', 'stopped_s_a', 'dco2', 'ddelay', 'dstop',
                      'b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'hold_active']])
        print(T, s, len(m), flush=True)
P = pd.concat(out, ignore_index=True); P.to_parquet('xai_vehicle_pairs.parquet'); print(P.shape, P.sid.nunique())
