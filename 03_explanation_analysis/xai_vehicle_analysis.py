"""Analyses 1-5 of protocol_xai_v2_vehicle_level.md."""
import json, warnings
import numpy as np, pandas as pd, lightgbm as lgb, shap
warnings.filterwarnings('ignore')
P = pd.read_parquet('xai_vehicle_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h', 'duration_s']]
P = P.merge(F, on='sid'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]
rng = np.random.default_rng(0)
sids = P.sid.unique()
# ---- 1 decomposition (cell-mean per vehicle first, then sums per recording)
P['bstop'] = P.b_stop >= 0.5   # baseline stopper: stopped in at least one of the other two seeds (b_stop is 0, .5 or 1)
P['bstop'] = P.b_stop > 0
Vm = P.groupby(['sid', 'vid']).agg(dco2=('dco2', 'mean'), base=('co2_g_a', 'mean'), bstop=('bstop', 'max'), ddelay=('ddelay', 'mean')).reset_index()
def rec_tot(g):
    return pd.Series({'gain_stoppers': g.loc[g.bstop, 'dco2'].sum(), 'cost_nonstoppers': g.loc[~g.bstop, 'dco2'].sum(), 'net': g.dco2.sum(), 'base': g.base.sum(),
                      'n_stop': g.bstop.sum(), 'n': len(g), 'dd_stop': g.loc[g.bstop, 'ddelay'].sum(), 'dd_non': g.loc[~g.bstop, 'ddelay'].sum()})
RT = Vm.groupby('sid').apply(rec_tot, include_groups=False)
def pooled(idx):
    s = RT.loc[idx].sum(); return pd.Series({'gain_stoppers_%': 100*s.gain_stoppers/s.base, 'cost_nonstoppers_%': 100*s.cost_nonstoppers/s.base, 'net_%': 100*s.net/s.base,
        'share_stoppers': s.n_stop/s.n, 'mean_g_stop': s.gain_stoppers/s.n_stop, 'mean_g_non': s.cost_nonstoppers/(s.n-s.n_stop),
        'mean_s_stop': s.dd_stop/s.n_stop, 'mean_s_non': s.dd_non/(s.n-s.n_stop)})
est = pooled(RT.index)
bs = pd.DataFrame([pooled(rng.choice(RT.index.values, len(RT))) for _ in range(5000)])
dec = pd.DataFrame({'estimate': est, 'ci_low': bs.quantile(.025), 'ci_high': bs.quantile(.975)}); dec.to_csv('xai_decomposition.csv'); print(dec.round(3))
# ---- 2 approach-level transfer
Pa = P.groupby(['sid', 'arm_in', 'vid']).dco2.mean().reset_index()
Ar = Pa.groupby(['sid', 'arm_in']).agg(m=('dco2', 'mean'), n=('dco2', 'size')).reset_index(); Ar = Ar[Ar.n >= 30]
G = Ar.groupby('sid').m.agg(['max', 'min', 'count']); G = G[G['count'] >= 2]
both = ((G['max'] > 0) & (G['min'] < 0)).mean(); spread = (G['max']-G['min']).median()
# arm-level CO2 change in % of baseline per arm
Pb = P.groupby(['sid', 'arm_in', 'vid']).agg(d=('dco2', 'mean'), b=('co2_g_a', 'mean')).reset_index().groupby(['sid', 'arm_in']).agg(d=('d', 'sum'), b=('b', 'sum'), n=('d', 'size')).reset_index()
Pb = Pb[Pb.n >= 30]; Pb['pct'] = 100*Pb.d/Pb.b
tr = {'recordings_with_both_signs': float(both), 'n_recordings': int(len(G)), 'median_spread_g_per_vehicle': float(spread), 'arms': int(len(Pb)),
      'share_arms_worse': float((Pb.pct > 0).mean()), 'share_arms_better': float((Pb.pct < 0).mean()), 'median_pct_arm': float(Pb.pct.median()),
      'p10_pct_arm': float(Pb.pct.quantile(.1)), 'p90_pct_arm': float(Pb.pct.quantile(.9))}
print(tr); json.dump(tr, open('xai_transfer.json', 'w'), indent=1)
# ---- 3 predictability: leave-one-day-out LightGBM on pre-deployment features
P['depart_frac'] = P.depart/P.duration_s
P['arm_share'] = P.groupby(['sid', 'test', 'cell_seed', 'arm_in']).vid.transform('size')/P.groupby(['sid', 'test', 'cell_seed']).vid.transform('size')
P['heavy'] = P.cls.isin(['truck', 'bus']).astype(float); P['car'] = (P.cls == 'car').astype(float)
for c in P.city.unique(): P['city_'+c] = (P.city == c).astype(float)
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'depart_frac', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h'] + ['city_'+c for c in sorted(P.city.unique())]
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)
y = P.dco2.values; X = P[feat].values.astype(float); days = P.day.values; pred = np.empty(len(P)); basepred = np.empty(len(P))
for d in np.unique(days):
    te = days == d; m = lgb.LGBMRegressor(**prm).fit(X[~te], y[~te]); pred[te] = m.predict(X[te]); basepred[te] = y[~te].mean()
r2 = 1-((y-pred)**2).sum()/((y-basepred)**2).sum()
# sort by predicted dCO2 (most negative first): share of net effect in each decile
P['pred'] = pred; P['dec'] = pd.qcut(P.pred.rank(method='first'), 10, labels=False)
lift = P.groupby('dec').agg(mean_pred=('pred', 'mean'), mean_obs=('dco2', 'mean'), n=('dco2', 'size'))
tot = P.dco2.sum(); lift['share_of_net'] = P.groupby('dec').dco2.sum()/tot
print('R2 lodo', r2); print(lift.round(3)); lift.to_csv('xai_vehicle_lift.csv')
# ---- 4 SHAP on a sample + per test
m = lgb.LGBMRegressor(**prm).fit(X, y)
sub = rng.choice(len(P), 20000, replace=False); sv = shap.TreeExplainer(m).shap_values(X[sub])
rank = pd.Series(np.abs(sv).mean(0), index=feat).sort_values(ascending=False); print(rank.round(4))
top3 = {}
for t in ['T1', 'T2', 'T3', 'T4']:
    ii = np.where(P.test.values == t)[0]; mt = lgb.LGBMRegressor(**prm).fit(X[ii], y[ii]); s_ = rng.choice(ii, 8000, replace=False)
    r = pd.Series(np.abs(shap.TreeExplainer(mt).shap_values(X[s_])).mean(0), index=feat).sort_values(ascending=False); top3[t] = list(r.index[:3]); print(t, list(r.index[:3]))
dep = {}
for f in rank.index[:3]:
    j = feat.index(f); xs = X[sub, j]
    if f in ('b_stop',): b = pd.cut(xs, [-.01, 0.01, 0.51, 1.01])
    else: b = pd.qcut(xs, 5, duplicates='drop')
    dep[f] = pd.Series(sv[:, j]).groupby(b).mean().round(3).to_dict()
    dep[f] = {str(k): v for k, v in dep[f].items()}
json.dump({'r2_lodo': float(r2), 'rank': rank.round(4).to_dict(), 'top3_by_test': top3, 'dependence': dep}, open('xai_vehicle_shap.json', 'w'), indent=1)
print(dep)
# ---- 5 mechanism
mech = P.groupby('hold_active').agg(mean_dco2=('dco2', 'mean'), mean_dstop=('dstop', 'mean'), mean_ddelay=('ddelay', 'mean'), n=('dco2', 'size')); print(mech.round(3)); mech.to_csv('xai_mechanism_vehicle.csv')
print('DONE')
