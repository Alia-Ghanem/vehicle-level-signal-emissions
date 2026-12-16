"""Adds the stop-avoiding controller (SAMP) to xai_compare_pairs.parquet with the same pairing as xai_compare_controllers.py (backup of the old file kept)."""
import shutil, numpy as np, pandas as pd
from pathlib import Path
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'; TAB = R/'v3_outputs/tables'
if not Path('xai_compare_pairs_before_samp.parquet').exists(): shutil.copy('xai_compare_pairs.parquet', 'xai_compare_pairs_before_samp.parquet')
old = pd.read_parquet('xai_compare_pairs_before_samp.parquet'); old = old[old.ctrl != 'SAMP']
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
cols = ['sid', 'city', 'vid', 'seed', 'depart', 'co2_g', 'timeLoss', 'stopped_s', 'mean_speed', 'arm_in', 'cls', 'block']
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=cols+['plan']); A = A[A.plan == 'actuated'].drop(columns='plan')
held = pd.read_csv(PROC/'06C_v3f_realistic_heldout_T1_vehicles.csv.gz', usecols=['sid']).sid.unique(); A = A[A.sid.isin(held)].reset_index(drop=True)
A['stop'] = (A.stopped_s > 0).astype(float)
base = {s: A[A.seed != s].groupby(['sid', 'vid']).agg(b_stop=('stop', 'mean'), b_stopped_s=('stopped_s', 'mean'), b_timeloss=('timeLoss', 'mean'), b_speed=('mean_speed', 'mean')) for s in [0, 1, 2]}
V0 = pd.read_csv('new_controller/samp_heldout_vehicles.csv.gz', usecols=cols); out = []
for s in [0, 1, 2]:
    V = V0[V0.seed == s].merge(keys, on=['sid', 'block']); a = A[A.seed == s]
    m = V.merge(a, on=['sid', 'vid'], suffixes=('', '_a')); assert len(m) == len(V), (s, len(m), len(V))
    m['dco2'] = m.co2_g-m.co2_g_a; m['ddelay'] = m.timeLoss-m.timeLoss_a; m['dstop'] = m.stopped_s-m.stopped_s_a
    m = m.join(base[s], on=['sid', 'vid']); m['ctrl'] = 'SAMP'; m['cell_seed'] = s
    out.append(m[['sid', 'city', 'vid', 'ctrl', 'cell_seed', 'depart', 'arm_in', 'cls', 'co2_g_a', 'dco2', 'ddelay', 'dstop', 'b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed']]); print('SAMP', s, len(m), flush=True)
N = pd.concat(out, ignore_index=True); N['day'] = N.sid.str.rsplit('_', n=1).str[0]; N['st'] = N.b_stop > 0
pd.concat([old, N], ignore_index=True).to_parquet('xai_compare_pairs.parquet'); print('ok', len(old), len(N))
