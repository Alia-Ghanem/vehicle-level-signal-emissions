"""Controller-agnostic paired vehicle-level explanation (decomposition, approach level, recording level, vehicle level, SHAP, leakage audit).
usage: python3 xai_pipeline.py "<controller name in xai_compare_pairs.parquet>" <tag>"""
import sys, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb, shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text
from joblib import Parallel, delayed
from pathlib import Path
warnings.filterwarnings('ignore'); CT, tag = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(0); out = {'controller': CT}
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'
C = pd.read_parquet('xai_compare_pairs.parquet'); P = C[C.ctrl == CT].reset_index(drop=True); F = pd.read_csv('xai_features_A.csv')
P = P.merge(F[['sid', 'cycle_s', 'veh_per_h', 'duration_s']], on='sid'); P['st'] = P.b_stop > 0
days = np.array(sorted(P.day.unique())); out['n_vehicle_cells'] = int(len(P)); out['n_recordings'] = int(P.sid.nunique()); out['n_days'] = int(len(days))
# ---------- 1 decomposition
def decomp(D):
    return D.groupby(['day', 'st']).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum'), ds=('dstop', 'sum')).unstack('st').fillna(0)
def summ(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum()
    return {'share_stoppers': s['n'][True]/s['n'].sum(), 'stoppers_pct_total': 100*s['d'][True]/T, 'non_pct_total': 100*s['d'][False]/T, 'net_pct': 100*s['d'].sum()/T,
            'stoppers_pct_own': 100*s['d'][True]/s['b'][True], 'non_pct_own': 100*s['d'][False]/s['b'][False], 'g_stoppers': s['d'][True]/s['n'][True], 'g_non': s['d'][False]/s['n'][False], 'g_all': s['d'].sum()/s['n'].sum(),
            'delay_stoppers': s['dd'][True]/s['n'][True], 'delay_non': s['dd'][False]/s['n'][False], 'delay_all': s['dd'].sum()/s['n'].sum(), 'stop_all': s['ds'].sum()/s['n'].sum()}
g = decomp(P); est = pd.Series(summ(g, g.index)); bs = pd.DataFrame([summ(g, rng.choice(g.index.values, len(g))) for _ in range(5000)])
dec = pd.DataFrame({'estimate': est, 'ci_low': bs.quantile(.025), 'ci_high': bs.quantile(.975)}); dec.to_csv(f'xai_pipe_{tag}_decomposition.csv'); print(dec.round(3))
rec = P.groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False); out['mean_of_recordings_net_pct'] = float(rec.mean()); out['share_recordings_gain'] = float((rec < 0).mean())
dday = P.groupby('day').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False); out['share_days_gain'] = float((dday < 0).mean())
# ---------- 2 approach level (same rule; placebo calibration from the actuated-vs-actuated pairs, computed earlier in xai_transfer.json)
v = P.groupby(['sid', 'arm_in', 'vid']).agg(d=('dco2', 'mean'), b=('co2_g_a', 'mean')).reset_index()
a = v.groupby(['sid', 'arm_in']).agg(m=('d', 'mean'), sd=('d', 'std'), n=('d', 'size'), tot=('d', 'sum'), btot=('b', 'sum')).reset_index(); a = a[a.n >= 30]
a['t'] = a.m/(a.sd/np.sqrt(a.n)); a['pct'] = 100*a.tot/a.btot; a.to_csv(f'xai_pipe_{tag}_approach_level.csv', index=False)
G = a.groupby('sid').agg(mx=('pct', 'max'), mn=('pct', 'min'), c=('pct', 'size')); G = G[G.c >= 2]
out['approach'] = {'n': int(len(a)), 'recordings': int(a.sid.nunique()), 'better': float((a.pct < 0).mean()), 'worse': float((a.pct > 0).mean()), 'sig_better': float((a.t < -1.96).mean()), 'sig_worse': float((a.t > 1.96).mean()),
                   'median_pct': float(a.pct.median()), 'p10': float(a.pct.quantile(.1)), 'p90': float(a.pct.quantile(.9)), 'recordings_both_signs': float(((G.mx > 0) & (G.mn < 0)).mean()), 'n_recordings_two_arms': int(len(G))}
# ---------- 3 recording level
Fh = F[F.sid.isin(P.sid.unique())].reset_index(drop=True); Fh['day'] = Fh.sid.str.rsplit('_', n=1).str[0]
X = pd.get_dummies(Fh.drop(columns=['sid', 'day']), columns=['city'], dtype=float); feat_r = list(X.columns); groups = Fh.day.values
Y = {'co2': P.groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False).reindex(Fh.sid).values,
     'delay': P.groupby('sid').ddelay.mean().reindex(Fh.sid).values}
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o): run = max(run, (len(p)-i)*p[j]); adj[j] = min(1, run)
    return adj
rows = []
for m in Y:
    for f in feat_r: r, p = spearmanr(X[f], Y[m]); rows.append({'target': m, 'feature': f, 'rho': r, 'p': p})
S = pd.DataFrame(rows); S['p_holm'] = holm(S.p.values); S.to_csv(f'xai_pipe_{tag}_spearman.csv', index=False); out['spearman_min_holm'] = float(S.p_holm.min())
def models():
    return {'ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0)), 'rf': RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0, n_jobs=1),
            'gbm': GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)}
Xv = X.values.astype(float)
def lodo(model, y):
    pred = np.empty(len(y)); base = np.empty(len(y))
    for gg in np.unique(groups):
        te = groups == gg; model.fit(Xv[~te], y[~te]); pred[te] = model.predict(Xv[te]); base[te] = y[~te].mean()
    return 1-((y-pred)**2).sum()/((y-base)**2).sum()
import os
res = []
for m in ([] if os.path.exists(f'xai_pipe_{tag}_recording_predictability.csv') else Y):
    for name in ['ridge', 'rf', 'gbm']:
        r2 = lodo(models()[name], Y[m]); p = np.nan
        if name == 'rf':
            perm = Parallel(n_jobs=4)(delayed(lodo)(models()['rf'], rng.permutation(Y[m])) for _ in range(200)); p = (1+np.sum(np.array(perm) >= r2))/(1+len(perm))
        res.append({'target': m, 'model': name, 'r2_lodo': r2, 'perm_p': p})
if res: pd.DataFrame(res).to_csv(f'xai_pipe_{tag}_recording_predictability.csv', index=False); print(pd.DataFrame(res).round(3))
# ---------- 4 vehicle level
P['arm_share'] = P.groupby(['sid', 'cell_seed', 'arm_in']).vid.transform('size')/P.groupby(['sid', 'cell_seed']).vid.transform('size')
P['heavy'] = P.cls.isin(['truck', 'bus']).astype(float); P['car'] = (P.cls == 'car').astype(float)
for c in P.city.unique(): P['city_'+c] = (P.city == c).astype(float)
cities = ['city_'+c for c in sorted(P.city.unique())]
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']+cities
n = len(P); leaf = max(50, n//150)
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=leaf, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4)
y = P.dco2.values; Xm = P[feat].values.astype(float); dd = P.day.values; pred = np.empty(n); bp = np.empty(n)
for d in days:
    te = dd == d; m = lgb.LGBMRegressor(**prm).fit(Xm[~te], y[~te]); pred[te] = m.predict(Xm[te]); bp[te] = y[~te].mean()
P['pred'] = pred; P['bp'] = bp; P['dec'] = pd.qcut(P.pred.rank(method='first'), 10, labels=False); P['dec_rule'] = pd.qcut((-P.b_timeloss).rank(method='first'), 10, labels=False)
def lift(D):
    tot = D.dco2.sum(); L = D.groupby('dec').agg(obs=('dco2', 'mean'), s=('dco2', 'sum')); Rr = D.groupby('dec_rule').s.sum() if 's' in D else None
    return {'r2': 1-((D.dco2-D.pred)**2).sum()/((D.dco2-D.bp)**2).sum(), 'top_g': L.obs[0], 'bottom_g': L.obs[9], 'top_share': L.s[0]/tot, 'slope': np.polyfit(D.pred, D.dco2, 1)[0], 'rule_top_g': D[D.dec_rule == 0].dco2.mean()}
est = lift(P); parts = {d: P[P.day == d] for d in days}; bsl = pd.DataFrame([lift(pd.concat([parts[d] for d in rng.choice(days, len(days))])) for _ in range(300)])
lt = pd.DataFrame({'estimate': pd.Series(est), 'ci_low': bsl.quantile(.025), 'ci_high': bsl.quantile(.975)}); lt.to_csv(f'xai_pipe_{tag}_vehicle_predictability.csv'); print(lt.round(3))
L = P.groupby('dec').agg(mean_pred=('pred', 'mean'), mean_obs=('dco2', 'mean'), n=('dco2', 'size')); L.to_csv(f'xai_pipe_{tag}_vehicle_lift.csv')
w = P.pivot_table(index=['sid', 'vid'], columns='cell_seed', values='dco2'); out['noise_corr_across_seeds'] = float(np.nanmean([w.corr().loc[0, 1], w.corr().loc[0, 2], w.corr().loc[1, 2]]))
# transparent rule: depth-3 tree on the two leading baseline features (leave-one-day-out R2 for depths 2-4) and the leaves of the tree fitted on all days
Xr = P[['b_timeloss', 'b_stop']].values; rr = {}
for depth in (2, 3, 4):
    pr = np.empty(n)
    for d in days:
        te = dd == d; pr[te] = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf*3, random_state=0).fit(Xr[~te], y[~te]).predict(Xr[te])
    rr[depth] = float(1-((y-pr)**2).sum()/((y-bp)**2).sum())
out['rule_r2_by_depth'] = rr; tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf*3, random_state=0).fit(Xr, y); out['rule_text'] = export_text(tr, feature_names=['b_timeloss', 'b_stop'])
# SHAP, stability across cities, dependence
mf = lgb.LGBMRegressor(**prm).fit(Xm, y); sub = rng.choice(n, min(20000, n), replace=False); sv = shap.TreeExplainer(mf).shap_values(Xm[sub])
rank = pd.Series(np.abs(sv).mean(0), index=feat).sort_values(ascending=False); top3 = {}
for c in sorted(P.city.unique()):
    ii = np.where(P.city.values == c)[0]; mt = lgb.LGBMRegressor(**{**prm, 'min_child_samples': max(50, len(ii)//150)}).fit(Xm[ii], y[ii]); s_ = rng.choice(ii, min(6000, len(ii)), replace=False)
    r = pd.Series(np.abs(shap.TreeExplainer(mt).shap_values(Xm[s_])).mean(0), index=feat).sort_values(ascending=False); top3[c] = list(r.index[:3])
dep = {}
for f, bins in [('b_timeloss', None), ('b_stop', [-.01, .01, .51, 1.01])]:
    j = feat.index(f); xs = Xm[:, j]; xsub = Xm[sub, j]; edges = bins if bins else list(np.unique(np.quantile(xsub, [0, .2, .4, .6, .8, 1.0])))
    if bins is None: edges[0] -= 1e-9
    cs = pd.cut(xsub, edges); co = pd.cut(xs, edges)
    dep[f] = {str(k): {'shap': float(vv), 'observed_mean_g': float(P.dco2[co == k].mean()), 'n_sub': int((cs == k).sum())} for k, vv in pd.Series(sv[:, feat.index(f)]).groupby(cs).mean().items()}
json.dump({'rank': rank.round(4).to_dict(), 'top3_by_city': top3, 'dependence': dep}, open(f'xai_pipe_{tag}_shap.json', 'w'), indent=1)
# ---------- 5 leakage audit (L1 recomputation, L3 identity, L4 permutation, L5/L6 variants)
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'stopped_s', 'timeLoss', 'mean_speed', 'plan']); A = A[(A.plan == 'actuated') & A.sid.isin(P.sid.unique())]; A['stop'] = (A.stopped_s > 0).astype(float)
piv = {c: A.pivot_table(index=['sid', 'vid'], columns='seed', values=c) for c in ['stop', 'stopped_s', 'timeLoss', 'mean_speed']}; chk = {}
for s in (0, 1, 2):
    oth = [x for x in (0, 1, 2) if x != s]; sb = P[P.cell_seed == s].set_index(['sid', 'vid']); sb = sb[~sb.index.duplicated()]
    for col, src in [('b_stop', 'stop'), ('b_stopped_s', 'stopped_s'), ('b_timeloss', 'timeLoss'), ('b_speed', 'mean_speed')]: chk[f'seed{s}_{col}'] = float(np.nanmax(np.abs(piv[src].loc[sb.index, oth].mean(axis=1).values-sb[col].values)))
    own = piv['stop'].loc[sb.index, s]; chk[f'seed{s}_status_differs_from_own_seed'] = float(1-((sb.b_stop > 0) == (own > 0)).mean())
out['L1'] = chk; out['L3'] = {'recordings_in_more_than_one_day': int((P.groupby('sid').day.nunique() > 1).sum()), 'vehicles_in_more_than_one_day': int((P.groupby(['sid', 'vid']).day.nunique() > 1).sum())}
def cv(ft, groups_, yv=None):
    yv = y if yv is None else yv; Xx = P[ft].values.astype(float); pr = np.empty(n); b = np.empty(n)
    for gg in np.unique(groups_):
        te = groups_ == gg; m = lgb.LGBMRegressor(**prm).fit(Xx[~te], yv[~te]); pr[te] = m.predict(Xx[te]); b[te] = yv[~te].mean()
    dc = pd.qcut(pd.Series(pr).rank(method='first'), 10, labels=False).values
    return float(1-((yv-pr)**2).sum()/((yv-b)**2).sum()), float(yv[dc == 0].mean())
base4 = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed']; recl = ['arm_share', 'cycle_s', 'veh_per_h']
rows = [('Full model, leave-one-day-out',)+cv(feat, dd), ('Without recording-level descriptors',)+cv([f for f in feat if f not in recl], dd), ('Baseline-behaviour features only',)+cv(base4, dd),
        ('Without baseline-behaviour features',)+cv([f for f in feat if f not in base4], dd), ('City, cycle length and vehicles per hour only',)+cv(cities+['cycle_s', 'veh_per_h'], dd),
        ('Leave-one-city-out (no city indicators)',)+cv([f for f in feat if f not in cities], P.city.values)]
perm = []
for k in range(10):
    yp = y.copy()
    for d in days: idx = np.where(dd == d)[0]; yp[idx] = rng.permutation(y[idx])
    perm.append(cv(feat, dd, yv=yp)[0])
out['L4_permuted_r2'] = {'mean': float(np.mean(perm)), 'max': float(np.max(perm))}
pd.DataFrame(rows, columns=['analysis', 'oof_r2', 'top_decile_mean_g']).to_csv(f'xai_pipe_{tag}_leakage_audit.csv', index=False); print(pd.DataFrame(rows).round(3))
out['vehicle'] = {k: float(v) for k, v in est.items()}; out['seeds'] = 3
json.dump(out, open(f'xai_pipe_{tag}.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:3000]); print('DONE')
