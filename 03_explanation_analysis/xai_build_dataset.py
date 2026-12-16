"""Builds the recording-level dataset of protocol_xai_v1.md from saved Paper 1 outputs (no new simulation)."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path('/mnt/project-files/thesis'); TAB = R/'v3_outputs/tables'; PROC = R/'v3_outputs/processed'
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz'); A = A[A.plan == 'actuated']

def kp(X):
    X = X.merge(keys, on=['sid', 'block'])
    return X.groupby('sid').agg(co2=('co2_g', 'mean'), nox=('nox_g', 'mean'), delay=('timeLoss', 'mean'))

cells = []
for T in ['T1', 'T2', 'T3', 'T4']:
    for s, f in [(0, f'06C_v3f_realistic_heldout_{T}_vehicles.csv.gz'), (1, f'06C_v3f_realistic_seedrep_{T}_s1_vehicles.csv.gz'),
                 (2, f'06C_v3f_realistic_seedrep_{T}_s2_vehicles.csv.gz')]:
        V = pd.read_csv(PROC/f); V = V[V.seed == s]
        ref = kp(A[A.seed == s]); pol = kp(V)
        d = 100*(pol/ref - 1); d = d.dropna(); d['test'] = T; d['seed'] = s; cells.append(d.reset_index())
C = pd.concat(cells)
C.to_csv('xai_cells.csv', index=False)
print(C.groupby(['test', 'seed']).sid.nunique().to_dict())
print(C.groupby('test')[['co2', 'nox', 'delay']].mean().round(2))

# features A (pre-deployment), from the actuated run (seed 0) and the scene audit
audit = pd.read_csv(R/'v2_outputs/tables/01_v2_scene_audit.csv')
audit['sid'] = audit.city+'/'+audit.scene
F = []
A0 = A[A.seed == 0]
for sid, g in A0.groupby('sid'):
    a = audit[audit.sid == sid].iloc[0]; dur = a.duration_s
    dep = np.sort(g.depart.values)
    c60 = np.histogram(dep, bins=np.arange(0, dur+60, 60))[0]; c10 = np.histogram(dep, bins=np.arange(0, dur+10, 10))[0]
    F.append({'sid': sid, 'city': g.city.iloc[0], 'duration_s': dur, 'cycle_s': a.cycle_s, 'veh_per_h': len(g)/dur*3600,
              'act_timeloss_s': g.timeLoss.mean(), 'act_stopped_share': g.stopped_s.sum()/g.pres_s.sum(),
              'act_mean_speed': g.mean_speed.mean(), 'heavy_share': g.cls.isin(['truck', 'bus']).mean(), 'trip_km': g.km.mean(),
              'cv_arrivals_60s': c60.std()/max(c60.mean(), 1e-9), 'dispersion_10s': c10.var()/max(c10.mean(), 1e-9)})
F = pd.DataFrame(F)
# features B (controller behaviour), from the decision logs
Bs = []
for T in ['T1', 'T2', 'T3', 'T4']:
    for s, f in [(0, f'06C_v3f_realistic_heldout_{T}_decisions.csv'), (1, f'06C_v3f_realistic_seedrep_{T}_s1_decisions.csv'),
                 (2, f'06C_v3f_realistic_seedrep_{T}_s2_decisions.csv')]:
        D = pd.read_csv(TAB/f); D = D[D.seed == s]; D['over'] = D.choice != 'actuated'
        D['hold'] = pd.to_numeric(D.choice.str.extract(r'hold_(\d+)')[0], errors='coerce')
        g = D.groupby('sid').apply(lambda x: pd.Series({'override_share': x.over.mean(), 'visible_veh': x.visible_vehicles.mean(),
                  'pred_gain': x.loc[x.over, 'predicted_co2_gain_%'].mean() if x.over.any() else np.nan, 'hold_len': x.hold.mean()}), include_groups=False)
        g['test'] = T; g['seed'] = s; Bs.append(g.reset_index())
B = pd.concat(Bs)
B.to_csv('xai_behaviour_cells.csv', index=False)
F.to_csv('xai_features_A.csv', index=False)
print(F.describe().round(2).T[['mean', 'min', 'max']]); print(len(F), 'recordings;', B.shape)
