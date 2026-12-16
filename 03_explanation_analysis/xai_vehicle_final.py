"""Corrected vehicle-level analysis (replaces xai_vehicle_analysis.py after the referee check).
Status of a vehicle in a cell = stopped in at least one of the OTHER two actuated seeds (per cell, not aggregated over cells);
all intervals are bootstrap intervals over the 16 recording days; decision blocks of the controller run."""
import json, warnings
import numpy as np, pandas as pd, lightgbm as lgb, shap
from pathlib import Path
warnings.filterwarnings('ignore')
rng = np.random.default_rng(0)
P = pd.read_parquet('xai_vehicle_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h', 'duration_s']]
P = P.merge(F, on='sid'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; P['st'] = P.b_stop > 0
days = np.array(sorted(P.day.unique())); print(len(P), P.sid.nunique(), len(days), 'days')
out = {}
def day_sums(D, st_col, d_cols):
    g = D.groupby(['day', st_col])
    return g[d_cols].sum().unstack(st_col).fillna(0)
def stats_from(S, base, cnt):
    pass
# ---------- 1 decomposition
def decomp(D, st='st'):
    g = D.groupby(['day', st]).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum'), ds=('dstop', 'sum')).unstack(st).fillna(0)
    return g
def summarise(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum()
    return {'share_stoppers': s['n'][True]/s['n'].sum(), 'stoppers_pct_total': 100*s['d'][True]/T, 'non_pct_total': 100*s['d'][False]/T, 'net_pct': 100*s['d'].sum()/T,
            'stoppers_pct_own': 100*s['d'][True]/s['b'][True], 'non_pct_own': 100*s['d'][False]/s['b'][False],
            'g_stoppers': s['d'][True]/s['n'][True], 'g_non': s['d'][False]/s['n'][False], 'g_all': s['d'].sum()/s['n'].sum(),
            'delay_stoppers': s['dd'][True]/s['n'][True], 'delay_non': s['dd'][False]/s['n'][False], 'delay_all': s['dd'].sum()/s['n'].sum(),
            'stop_stoppers': s['ds'][True]/s['n'][True], 'stop_non': s['ds'][False]/s['n'][False], 'stop_all': s['ds'].sum()/s['n'].sum()}
def boot(g, B=5000):
    est = pd.Series(summarise(g, g.index)); bs = pd.DataFrame([summarise(g, rng.choice(g.index.values, len(g))) for _ in range(B)])
    return pd.DataFrame({'estimate': est, 'ci_low': bs.quantile(.025), 'ci_high': bs.quantile(.975)})
dec = boot(decomp(P)); dec.to_csv('xai_decomposition.csv'); print(dec.round(3))
# mean over recordings for comparison with the recording-level analysis
rec = P.groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False); out['mean_of_recordings_net_pct'] = float(rec.mean()); out['share_recordings_gain'] = float((rec < 0).mean())
out['n_vehicle_cells'] = int(len(P)); out['vehicles_per_cell_range'] = [int(P.groupby(['test', 'cell_seed']).size().min()), int(P.groupby(['test', 'cell_seed']).size().max())]
print(out)
# ---------- placebo: actuated vs actuated, same rule (status from the third seed) and the contaminated rule (status includes the reference run)
R = Path('/mnt/project-files/thesis/v3_outputs/processed')
A = pd.read_csv(R/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'co2_g', 'stopped_s', 'timeLoss', 'plan']); A = A[A.plan == 'actuated']
ref_set = P[['sid', 'vid', 'day']].drop_duplicates(); A = A.merge(ref_set, on=['sid', 'vid'])
rows = []; vd = []
for ref, alt, third in [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (2, 1, 0), (0, 2, 1)]:
    a = A[A.seed == ref].set_index(['sid', 'vid']); b = A[A.seed == alt].set_index(['sid', 'vid']); c = A[A.seed == third].set_index(['sid', 'vid'])
    d = pd.DataFrame({'dco2': b.co2_g-a.co2_g, 'co2_g_a': a.co2_g, 'ddelay': b.timeLoss-a.timeLoss, 'dstop': b.stopped_s-a.stopped_s, 'day': a.day, 'st': c.stopped_s > 0, 'st_cont': (c.stopped_s > 0) | (a.stopped_s > 0)}).dropna().reset_index()
    for name, col in [('same_rule', 'st'), ('contaminated', 'st_cont')]:
        s = summarise(decomp(d, col), decomp(d, col).index); rows.append({'perm': f'{ref}-{alt}', 'rule': name, 'stoppers_pct_total': s['stoppers_pct_total'], 'non_pct_total': s['non_pct_total'], 'net_pct': s['net_pct']})
    vd.append(d[['sid', 'vid', 'dco2', 'co2_g_a']].assign(pair=f'{ref}-{alt}'))
pl = pd.DataFrame(rows); pl.to_csv('xai_placebo.csv', index=False); print(pl.groupby('rule')[['stoppers_pct_total', 'non_pct_total', 'net_pct']].agg(['min', 'max', 'mean']).round(2))
# ---------- 2 approach level, with t-statistics and the same analysis on the placebo pairs
def approach_table(D):
    v = D.groupby(['sid', 'arm_in', 'vid']).agg(d=('dco2', 'mean'), b=('co2_g_a', 'mean')).reset_index()
    a = v.groupby(['sid', 'arm_in']).agg(m=('d', 'mean'), sd=('d', 'std'), n=('d', 'size'), tot=('d', 'sum'), btot=('b', 'sum')).reset_index(); a = a[a.n >= 30]
    a['t'] = a.m/(a.sd/np.sqrt(a.n)); a['pct'] = 100*a.tot/a.btot; return a
AP = approach_table(P)
armmap = P[['sid', 'vid', 'arm_in']].drop_duplicates()
PL = pd.concat(vd).groupby(['sid', 'vid']).dco2.mean().reset_index().merge(armmap, on=['sid', 'vid']).merge(P.groupby(['sid', 'vid']).co2_g_a.mean().reset_index(), on=['sid', 'vid'])
PLa = PL.assign(dco2=PL.dco2).groupby(['sid', 'arm_in']).agg(m=('dco2', 'mean'), sd=('dco2', 'std'), n=('dco2', 'size'), tot=('dco2', 'sum'), btot=('co2_g_a', 'sum')).reset_index(); PLa = PLa[PLa.n >= 30]
PLa['t'] = PLa.m/(PLa.sd/np.sqrt(PLa.n)); PLa['pct'] = 100*PLa.tot/PLa.btot
def share(a): return {'n': int(len(a)), 'better': float((a.pct < 0).mean()), 'worse': float((a.pct > 0).mean()), 'sig_better': float((a.t < -1.96).mean()), 'sig_worse': float((a.t > 1.96).mean()),
                      'median_pct': float(a.pct.median()), 'p10': float(a.pct.quantile(.1)), 'p90': float(a.pct.quantile(.9))}
tr = {'controller': share(AP), 'placebo': share(PLa)}
G = AP.groupby('sid').agg(mx=('pct', 'max'), mn=('pct', 'min'), c=('pct', 'size')); G = G[G.c >= 2]
tr['controller']['recordings_both_signs'] = float(((G.mx > 0) & (G.mn < 0)).mean()); tr['controller']['n_recordings'] = int(len(G))
sg = AP.groupby('sid').apply(lambda x: ((x.t < -1.96).any() and (x.t > 1.96).any()), include_groups=False); tr['controller']['recordings_sig_both'] = float(sg.mean())
Gp = PLa.groupby('sid').agg(mx=('pct', 'max'), mn=('pct', 'min'), c=('pct', 'size')); Gp = Gp[Gp.c >= 2]; tr['placebo']['recordings_both_signs'] = float(((Gp.mx > 0) & (Gp.mn < 0)).mean())

# single-pair placebo calibration of the approach-level rule (added after the referee check: pooling six ordered pairs averages every difference with its mirror image and gives exact zeros)
sp = []
for pr, g in pd.concat(vd).groupby('pair'):
    G = g.merge(armmap, on=['sid', 'vid']).groupby(['sid', 'arm_in', 'vid']).agg(d=('dco2', 'mean'), b=('co2_g_a', 'mean')).reset_index()
    a = G.groupby(['sid', 'arm_in']).agg(m=('d', 'mean'), sd=('d', 'std'), n=('d', 'size'), tot=('d', 'sum'), btot=('b', 'sum')).reset_index(); a = a[a.n >= 30]; a['t'] = a.m/(a.sd/np.sqrt(a.n)); a['pct'] = 100*a.tot/a.btot
    sp.append({'pair': pr, 'n': int(len(a)), 'sig_better': float((a.t < -1.96).mean()), 'sig_worse': float((a.t > 1.96).mean()), 'better': float((a.pct < 0).mean())})
spd = pd.DataFrame(sp); tr['placebo_single_pairs'] = spd.to_dict('records'); print(spd.round(3))
print(json.dumps(tr, indent=1)); json.dump(tr, open('xai_transfer.json', 'w'), indent=1); AP.to_csv('xai_approach_level.csv', index=False)
# ---------- 3 predictability
P['depart_frac'] = P.depart/P.duration_s
P['arm_share'] = P.groupby(['sid', 'test', 'cell_seed', 'arm_in']).vid.transform('size')/P.groupby(['sid', 'test', 'cell_seed']).vid.transform('size')
P['heavy'] = P.cls.isin(['truck', 'bus']).astype(float); P['car'] = (P.cls == 'car').astype(float)
for c in P.city.unique(): P['city_'+c] = (P.city == c).astype(float)
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']   # depart_frac removed 2026-10-30: realised insertion time of the controller run, post-treatment + ['city_'+c for c in sorted(P.city.unique())]
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)
y = P.dco2.values; X = P[feat].values.astype(float); dd = P.day.values; pred = np.empty(len(P)); bp = np.empty(len(P))
for d in days:
    te = dd == d; m = lgb.LGBMRegressor(**prm).fit(X[~te], y[~te]); pred[te] = m.predict(X[te]); bp[te] = y[~te].mean()
P['pred'] = pred; P['bp'] = bp
def r2_of(D): return 1-((D.dco2-D.pred)**2).sum()/((D.dco2-D.bp)**2).sum()
P['dec'] = pd.qcut(P.pred.rank(method='first'), 10, labels=False)
P['dec_rule'] = pd.qcut((-P.b_timeloss).rank(method='first'), 10, labels=False)   # comparator: baseline time loss only (largest = decile 0)
def lift_stats(D):
    tot = D.dco2.sum(); L = D.groupby('dec').agg(pred=('pred', 'mean'), obs=('dco2', 'mean'), s=('dco2', 'sum')); R_ = D.groupby('dec_rule').agg(s=('dco2', 'sum'))
    return {'r2': r2_of(D), 'top_share': L.s[0]/tot, 'bottom_share': L.s[9]/tot, 'top_obs': L.obs[0], 'bottom_obs': L.obs[9], 'rule_top_share': R_.s[0]/tot, 'slope': np.polyfit(D.pred, D.dco2, 1)[0]}
est = lift_stats(P); ds = P.groupby('day'); parts = {d: P[P.day == d] for d in days}
bsl = pd.DataFrame([lift_stats(pd.concat([parts[d] for d in rng.choice(days, len(days))])) for _ in range(300)])
lt = pd.DataFrame({'estimate': pd.Series(est), 'ci_low': bsl.quantile(.025), 'ci_high': bsl.quantile(.975)}); lt.to_csv('xai_vehicle_predictability.csv'); print(lt.round(3))
L = P.groupby('dec').agg(mean_pred=('pred', 'mean'), mean_obs=('dco2', 'mean'), n=('dco2', 'size')); L['share_of_net'] = P.groupby('dec').dco2.sum()/P.dco2.sum(); L.to_csv('xai_vehicle_lift.csv'); print(L.round(3))
# seed-to-seed noise: correlation of a vehicle's dCO2 across seeds within a test
w = P.pivot_table(index=['sid', 'vid', 'test'], columns='cell_seed', values='dco2'); out['noise_corr_across_seeds'] = float(np.nanmean([w.corr().loc[0, 1], w.corr().loc[0, 2], w.corr().loc[1, 2]]))
# ---------- 4 SHAP (final model on a sample), observed means per bin, top 3 per test
m = lgb.LGBMRegressor(**prm).fit(X, y)
sub = rng.choice(len(P), 20000, replace=False); sv = shap.TreeExplainer(m).shap_values(X[sub])
rank = pd.Series(np.abs(sv).mean(0), index=feat).sort_values(ascending=False); print(rank.round(3))
top3 = {}
for t in ['T1', 'T2', 'T3', 'T4']:
    ii = np.where(P.test.values == t)[0]; mt = lgb.LGBMRegressor(**prm).fit(X[ii], y[ii]); s_ = rng.choice(ii, 8000, replace=False)
    r = pd.Series(np.abs(shap.TreeExplainer(mt).shap_values(X[s_])).mean(0), index=feat).sort_values(ascending=False); top3[t] = list(r.index[:3])
dep = {}
for f, bins in [('b_timeloss', None), ('b_stop', [-.01, .01, .51, 1.01])]:
    j = feat.index(f); xs = X[:, j]; xsub = X[sub, j]
    edges = bins if bins else list(np.unique(np.quantile(xsub, [0, .2, .4, .6, .8, 1.0])))
    if bins is None: edges[0] -= 1e-9
    cs = pd.cut(xsub, edges); co = pd.cut(xs, edges)
    dep[f] = {str(k): {'shap': float(v), 'observed_mean_g': float(P.dco2[co == k].mean()), 'n_sub': int((cs == k).sum())} for k, v in pd.Series(sv[:, j]).groupby(cs).mean().items()}
j = feat.index('veh_per_h'); cs = pd.cut(X[sub, j], [0, 1450, 4000]); dep['veh_per_h'] = {str(k): float(v) for k, v in pd.Series(sv[:, j]).groupby(cs).mean().items()}
json.dump({'rank': rank.round(4).to_dict(), 'top3_by_test': top3, 'dependence': dep, 'mean_prediction': float(np.mean(pred))}, open('xai_vehicle_shap.json', 'w'), indent=1); print(top3); print(json.dumps(dep, indent=1)[:1800])
# ---------- 5 mechanism incl. CO2
mech = P.groupby('hold_active').agg(mean_dco2=('dco2', 'mean'), mean_dstop=('dstop', 'mean'), mean_ddelay=('ddelay', 'mean'), n=('dco2', 'size')); mech.to_csv('xai_mechanism_vehicle.csv'); print(mech.round(3))
json.dump(out, open('xai_extra.json', 'w'), indent=1); print('DONE')
