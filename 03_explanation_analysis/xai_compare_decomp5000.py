"""Same paired vehicle-level explanation for the comparison controllers (Max-Pressure, PPO) from saved runs; no new simulation.
Status of a vehicle = stopped in at least one of the OTHER two actuated seeds (as for the twin controller); decision blocks of the twin controller define the analysed vehicles."""
import json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
warnings.filterwarnings('ignore'); rng = np.random.default_rng(0)
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'; TAB = R/'v3_outputs/tables'
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
cols = ['sid', 'city', 'vid', 'seed', 'depart', 'co2_g', 'timeLoss', 'stopped_s', 'mean_speed', 'arm_in', 'cls', 'block']
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=cols+['plan']); A = A[A.plan == 'actuated'].drop(columns='plan')
held = pd.read_csv(PROC/'06C_v3f_realistic_heldout_T1_vehicles.csv.gz', usecols=['sid']).sid.unique(); A = A[A.sid.isin(held)].reset_index(drop=True)
A['stop'] = (A.stopped_s > 0).astype(float)
base = {s: A[A.seed != s].groupby(['sid', 'vid']).agg(b_stop=('stop', 'mean'), b_stopped_s=('stopped_s', 'mean'), b_timeloss=('timeLoss', 'mean'), b_speed=('mean_speed', 'mean')) for s in [0, 1, 2]}
CTRL = {'Max-Pressure': '06C_v3g_maxpressure_heldout_vehicles.csv.gz', 'PPO (275k steps, with upstream report)': '06C_v3g_rl_info_heldout_vehicles.csv.gz',
        'PPO (275k steps, local detectors)': '06C_v3g_rl_local_heldout_vehicles.csv.gz', 'PPO (800k steps, with upstream report)': '06C_v3l_rl_long_heldout_vehicles.csv.gz'}
C = pd.read_parquet('xai_compare_pairs.parquet')
C['day'] = C.sid.str.rsplit('_', n=1).str[0]; C['st'] = C.b_stop > 0
# add the twin controller (T1..T4) from the main dataset for the same table
P = pd.read_parquet('xai_vehicle_pairs.parquet'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; P['st'] = P.b_stop > 0
CTRL = {'Max-Pressure': 1, 'PPO (275k steps, with upstream report)': 1, 'PPO (275k steps, local detectors)': 1, 'PPO (800k steps, with upstream report)': 1}
def decomp(D):
    g = D.groupby(['day', 'st']).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum')).unstack('st').fillna(0); return g
def summ(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum()
    return {'share_stoppers': s['n'][True]/s['n'].sum(), 'stoppers_pct': 100*s['d'][True]/T, 'non_pct': 100*s['d'][False]/T, 'net_pct': 100*s['d'].sum()/T, 'delay_all': s['dd'].sum()/s['n'].sum(),
            'delay_stoppers': s['dd'][True]/s['n'][True], 'delay_non': s['dd'][False]/s['n'][False]}
def boot(D, B=5000):
    g = decomp(D); est = pd.Series(summ(g, g.index)); bs = pd.DataFrame([summ(g, rng.choice(g.index.values, len(g))) for _ in range(B)])
    r = D.groupby('sid').apply(lambda x: x.dco2.sum()/x.co2_g_a.sum(), include_groups=False)
    return pd.DataFrame({'est': est, 'lo': bs.quantile(.025), 'hi': bs.quantile(.975)}), float((r < 0).mean()), int(len(D)), int(D.sid.nunique())
rows = []
for name, D in [('Twin controller (T1)', P[P.test == 'T1']), ('Twin controller (T1 to T4)', P)] + [(k, C[C.ctrl == k]) for k in CTRL]:
    t, gain, n, ns = boot(D); r = {'controller': name, 'vehicle_cells': n, 'recordings': ns, 'recordings_with_co2_gain': gain}
    for k in t.index: r[k] = t.loc[k, 'est']; r[k+'_lo'] = t.loc[k, 'lo']; r[k+'_hi'] = t.loc[k, 'hi']
    rows.append(r); print(name, {k: round(v, 2) for k, v in r.items() if k in ('net_pct', 'stoppers_pct', 'non_pct', 'delay_all', 'recordings_with_co2_gain')}, flush=True)
pd.DataFrame(rows).to_csv('xai_compare_controllers.csv', index=False)
