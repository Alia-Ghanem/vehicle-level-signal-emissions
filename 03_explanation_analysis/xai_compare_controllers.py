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
out = []
for name, f in CTRL.items():
    V0 = pd.read_csv(PROC/f, usecols=cols)
    for s in [0, 1, 2]:
        V = V0[V0.seed == s].merge(keys, on=['sid', 'block']); a = A[A.seed == s]
        m = V.merge(a, on=['sid', 'vid'], suffixes=('', '_a')); assert len(m) == len(V), (name, s, len(m), len(V))
        m['dco2'] = m.co2_g-m.co2_g_a; m['ddelay'] = m.timeLoss-m.timeLoss_a; m['dstop'] = m.stopped_s-m.stopped_s_a
        m = m.join(base[s], on=['sid', 'vid']); m['ctrl'] = name; m['cell_seed'] = s
        out.append(m[['sid', 'city', 'vid', 'ctrl', 'cell_seed', 'depart', 'arm_in', 'cls', 'co2_g_a', 'dco2', 'ddelay', 'dstop', 'b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed']]); print(name, s, len(m), flush=True)
C = pd.concat(out, ignore_index=True); C['day'] = C.sid.str.rsplit('_', n=1).str[0]; C['st'] = C.b_stop > 0; C.to_parquet('xai_compare_pairs.parquet')
# add the twin controller (T1..T4) from the main dataset for the same table
P = pd.read_parquet('xai_vehicle_pairs.parquet'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; P['st'] = P.b_stop > 0
def decomp(D):
    g = D.groupby(['day', 'st']).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum')).unstack('st').fillna(0); return g
def summ(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum()
    return {'share_stoppers': s['n'][True]/s['n'].sum(), 'stoppers_pct': 100*s['d'][True]/T, 'non_pct': 100*s['d'][False]/T, 'net_pct': 100*s['d'].sum()/T, 'delay_all': s['dd'].sum()/s['n'].sum(),
            'delay_stoppers': s['dd'][True]/s['n'][True], 'delay_non': s['dd'][False]/s['n'][False]}
def boot(D, B=2000):
    g = decomp(D); est = pd.Series(summ(g, g.index)); bs = pd.DataFrame([summ(g, rng.choice(g.index.values, len(g))) for _ in range(B)])
    r = D.groupby('sid').apply(lambda x: x.dco2.sum()/x.co2_g_a.sum(), include_groups=False)
    return pd.DataFrame({'est': est, 'lo': bs.quantile(.025), 'hi': bs.quantile(.975)}), float((r < 0).mean()), int(len(D)), int(D.sid.nunique())
rows = []
for name, D in [('Twin controller (T1)', P[P.test == 'T1']), ('Twin controller (T1 to T4)', P)] + [(k, C[C.ctrl == k]) for k in CTRL]:
    t, gain, n, ns = boot(D); r = {'controller': name, 'vehicle_cells': n, 'recordings': ns, 'recordings_with_co2_gain': gain}
    for k in t.index: r[k] = t.loc[k, 'est']; r[k+'_lo'] = t.loc[k, 'lo']; r[k+'_hi'] = t.loc[k, 'hi']
    rows.append(r); print(name, {k: round(v, 2) for k, v in r.items() if k in ('net_pct', 'stoppers_pct', 'non_pct', 'delay_all', 'recordings_with_co2_gain')}, flush=True)
pd.DataFrame(rows).to_csv('xai_compare_controllers.csv', index=False)
# transfer: out-of-fold prediction of the twin controller's model (leave-one-day-out) applied to the effect of the other controllers on the same vehicle-cells
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']
F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h']]
def prep(D, with_share=True):
    D = D.merge(F, on='sid'); D['heavy'] = D.cls.isin(['truck', 'bus']).astype(float); D['car'] = (D.cls == 'car').astype(float)
    k = ['sid', 'cell_seed'] + (['test'] if 'test' in D else ['ctrl']); D['arm_share'] = D.groupby(k+['arm_in']).vid.transform('size')/D.groupby(k).vid.transform('size'); return D
P = prep(P); C = prep(C)
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)
days = np.array(sorted(P.day.unique())); T1 = P[P.test == 'T1'].reset_index(drop=True)
# own model per controller (leave-one-day-out), and transfer from the twin controller's model trained on all conditions but the held-out day
def lodo(Dtr, Dev, target='dco2'):
    pred = np.full(len(Dev), np.nan); 
    for d in days:
        tr = Dtr[Dtr.day != d]; te = (Dev.day == d).values
        m = lgb.LGBMRegressor(**prm).fit(tr[feat].values.astype(float), tr[target].values); pred[te] = m.predict(Dev.loc[te, feat].values.astype(float))
    return pred
def score(y, pred, base_mean):
    r2 = 1-((y-pred)**2).sum()/((y-base_mean)**2).sum(); dec = pd.qcut(pd.Series(pred).rank(method='first'), 10, labels=False).values
    top = y[dec == 0].sum()/y.sum(); return r2, top, float(np.corrcoef(pred, y)[0, 1])
res = []
for k in CTRL:
    Dk = C[C.ctrl == k].reset_index(drop=True); y = Dk.dco2.values
    own = lodo(Dk, Dk); r2o, topo, co = score(y, own, y.mean())
    tr_pred = lodo(P, Dk)   # twin model (all four conditions) trained without the held-out day
    r2t, topt, ct = score(y, tr_pred, y.mean())
    w = Dk.pivot_table(index=['sid', 'vid'], columns='cell_seed', values='dco2'); nc = float(np.nanmean([w.corr().loc[0, 1], w.corr().loc[0, 2], w.corr().loc[1, 2]]))
    res.append({'controller': k, 'noise_corr_across_seeds': nc, 'own_r2': r2o, 'own_top_decile_share': topo, 'own_corr': co, 'transfer_r2': r2t, 'transfer_top_decile_share': topt, 'transfer_corr': ct}); print(res[-1], flush=True)
# twin model on its own T1 cells for reference
y = T1.dco2.values; own = lodo(T1, T1); r2o, topo, co = score(y, own, y.mean())
w = T1.pivot_table(index=['sid', 'vid'], columns='cell_seed', values='dco2'); nc = float(np.nanmean([w.corr().loc[0, 1], w.corr().loc[0, 2], w.corr().loc[1, 2]]))
res.insert(0, {'controller': 'Twin controller (T1)', 'noise_corr_across_seeds': nc, 'own_r2': r2o, 'own_top_decile_share': topo, 'own_corr': co, 'transfer_r2': np.nan, 'transfer_top_decile_share': np.nan, 'transfer_corr': np.nan})
pd.DataFrame(res).to_csv('xai_compare_transfer.csv', index=False); print(pd.DataFrame(res).round(3).T); print('DONE')
