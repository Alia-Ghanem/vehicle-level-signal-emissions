"""Leakage audit L1-L7 of protocol_xai_v3_null_and_leakage.md (+ deviations). Writes xai_leakage_audit.json / .csv."""
import json, warnings, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
warnings.filterwarnings('ignore'); rng = np.random.default_rng(1)
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'
P = pd.read_parquet('xai_vehicle_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h', 'duration_s']]
P = P.merge(F, on='sid'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; out = {}
# ---- L1 independent recomputation of the leave-seed-out baseline
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'stopped_s', 'timeLoss', 'mean_speed', 'plan']); A = A[A.plan == 'actuated']
A['stop'] = (A.stopped_s > 0).astype(float); A = A[A.sid.isin(P.sid.unique())]
piv = {c: A.pivot_table(index=['sid', 'vid'], columns='seed', values=c) for c in ['stop', 'stopped_s', 'timeLoss', 'mean_speed']}
chk = {}
for s in (0, 1, 2):
    others = [x for x in (0, 1, 2) if x != s]; sub = P[P.cell_seed == s].set_index(['sid', 'vid'])
    sub = sub[~sub.index.duplicated()]
    for col, src in [('b_stop', 'stop'), ('b_stopped_s', 'stopped_s'), ('b_timeloss', 'timeLoss'), ('b_speed', 'mean_speed')]:
        ref = piv[src].loc[sub.index, others].mean(axis=1)
        chk[f'seed{s}_{col}'] = float(np.nanmax(np.abs(ref.values - sub[col].values)))
        # the own-seed value must not be what was used: the correlation with the own-seed value must be below 1 and the value must differ somewhere
    own = piv['stop'].loc[sub.index, s]; chk[f'seed{s}_b_stop_equals_own_seed_share'] = float(((sub.b_stop > 0) == (own > 0)).mean())
out['L1_max_abs_diff_recomputed_vs_stored'] = chk
# ---- L2 feature availability
P['arm_share'] = P.groupby(['sid', 'test', 'cell_seed', 'arm_in']).vid.transform('size')/P.groupby(['sid', 'test', 'cell_seed']).vid.transform('size')
P['heavy'] = P.cls.isin(['truck', 'bus']).astype(float); P['car'] = (P.cls == 'car').astype(float)
for c in P.city.unique(): P['city_'+c] = (P.city == c).astype(float)
cities = ['city_'+c for c in sorted(P.city.unique())]
fam = {'baseline_behaviour (other two actuated seeds)': ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed'],
       'vehicle (known on arrival)': ['heavy', 'car', 'arm_in'],
       'recording-level (descriptors of the whole recording)': ['arm_share', 'cycle_s', 'veh_per_h'], 'site': cities}
import re
out['L2_features'] = fam; banned = {'dco2', 'ddelay', 'dstop', 'hold_active', 'co2_g_a', 'timeLoss_a', 'stopped_s_a', 'arrival'}
allf = sum(fam.values(), []); txt = open('xai_vehicle_final.py').read(); mf = re.search(r"feat = (\[.*?\])", txt).group(1); out['L2_feature_list_in_analysis_script'] = mf; out['L2_audit_features_match_analysis_script'] = bool(all(f in mf or f.startswith('city_') for f in allf)); out['L2_no_outcome_feature'] = bool(not (set(allf) & banned)); out['L7_hold_active_not_a_feature'] = bool('hold_active' not in mf and 'hold_active' not in allf)
# ---- L3 identity overlap
out['L3_recordings'] = int(P.sid.nunique()); out['L3_days'] = int(P.day.nunique())
out['L3_recording_in_more_than_one_day'] = int((P.groupby('sid').day.nunique() > 1).sum())
cnt = P.groupby(['sid', 'vid']).day.nunique(); out['L3_vehicle_in_more_than_one_day'] = int((cnt > 1).sum())
# ---- CV helpers
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)
y = P.dco2.values
def cv(feat, groups, yv=None, params=prm):
    yv = y if yv is None else yv; X = P[feat].values.astype(float); pred = np.empty(len(P)); bp = np.empty(len(P))
    for g in np.unique(groups):
        te = groups == g; m = lgb.LGBMRegressor(**params).fit(X[~te], yv[~te]); pred[te] = m.predict(X[te]); bp[te] = yv[~te].mean()
    r2 = 1-((yv-pred)**2).sum()/((yv-bp)**2).sum()
    dec = pd.qcut(pd.Series(pred).rank(method='first'), 10, labels=False).values; top = yv[dec == 0].sum()/yv.sum()
    return float(r2), float(top)
days = P.day.values; full = fam['baseline_behaviour (other two actuated seeds)'] + fam['vehicle (known on arrival)'] + fam['recording-level (descriptors of the whole recording)'] + cities
rows = []
r2, tp = cv(full, days); rows.append(('full model, leave-one-day-out', r2, tp))
nolook = [f for f in full if f not in fam['recording-level (descriptors of the whole recording)']]
r2, tp = cv(nolook, days); rows.append(('(a) without recording-level descriptors, leave-one-day-out', r2, tp))
nob = [f for f in full if f not in fam['baseline_behaviour (other two actuated seeds)']]
r2, tp = cv(nob, days); rows.append(('(b) without baseline-behaviour features, leave-one-day-out', r2, tp))
r2, tp = cv(cities + ['cycle_s', 'veh_per_h'], days); rows.append(('(c) city, cycle length and vehicles per hour only, leave-one-day-out', r2, tp))
r2, tp = cv(fam['baseline_behaviour (other two actuated seeds)'], days); rows.append(('(d) baseline-behaviour features only, leave-one-day-out', r2, tp))
r2, tp = cv([f for f in full if f not in cities], P.city.values); rows.append(('leave-one-city-out (no city indicators)', r2, tp))
# ---- L4 permutation: shuffle the target within each day, 10 permutations
perm = []
for k in range(10):
    yp = y.copy()
    for d in np.unique(days):
        idx = np.where(days == d)[0]; yp[idx] = rng.permutation(y[idx])
    perm.append(cv(full, days, yv=yp)[0])
out['L4_permuted_r2'] = {'values': perm, 'mean': float(np.mean(perm)), 'max': float(np.max(perm))}
res = pd.DataFrame(rows, columns=['analysis', 'oof_r2', 'top_decile_share_of_net']); res.to_csv('xai_leakage_audit.csv', index=False)
out['L5_L6'] = res.to_dict('records'); json.dump(out, open('xai_leakage_audit.json', 'w'), indent=1); print(res.round(3).to_string()); print(json.dumps({k: v for k, v in out.items() if k not in ('L5_L6',)}, indent=1)[:2500])
