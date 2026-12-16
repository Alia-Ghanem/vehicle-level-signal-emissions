"""Status-gated additive model (SGA), protocol_xai_v4_new_controller_and_model.md: two EBM heads (interactions = 0), one per baseline status, leave-one-day-out.
usage: python3 xai_sga.py"""
import json, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb, catboost as cb
from interpret.glassbox import ExplainableBoostingRegressor
warnings.filterwarnings('ignore')
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']
C0 = pd.read_parquet('xai_compare_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h']]
def prep(CT):
    C = C0[C0.ctrl == CT].reset_index(drop=True).merge(F, on='sid'); C['heavy'] = C.cls.isin(['truck', 'bus']).astype(float); C['car'] = (C.cls == 'car').astype(float)
    C['arm_share'] = C.groupby(['sid', 'cell_seed', 'arm_in']).vid.transform('size')/C.groupby(['sid', 'cell_seed']).vid.transform('size'); return C
def ebm(): return ExplainableBoostingRegressor(interactions=0, max_bins=64, learning_rate=0.03, max_rounds=2000, outer_bags=4, min_samples_leaf=100, random_state=0, n_jobs=4)
def sga_fit(X, y, st):
    return {s: ebm().fit(X[st == s], y[st == s]) for s in (True, False)}
def sga_pred(H, X, st):
    p = np.empty(len(X))
    for s in (True, False):
        k = st == s
        if k.any(): p[k] = H[s].predict(X[k])
    return p
leaf_of = lambda n: max(50, n//150)
def eleven(n):
    leaf = leaf_of(n)
    return {'Single feature (baseline time loss, linear)': lambda: make_pipeline(StandardScaler(), Ridge(1.0)), 'Ridge regression': lambda: make_pipeline(StandardScaler(), Ridge(10.0)),
     'Decision tree (depth 3)': lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf, random_state=0),
     'Explainable boosting machine': lambda: ExplainableBoostingRegressor(interactions=0, outer_bags=4, max_rounds=300, random_state=0, n_jobs=4),
     'Random forest': lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf//2, max_features=0.6, n_jobs=4, random_state=0),
     'Extra trees': lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=leaf//2, max_features=0.8, n_jobs=4, random_state=0),
     'Histogram gradient boosting': lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=leaf, random_state=0),
     'LightGBM': lambda: lgb.LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=leaf, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4),
     'XGBoost': lambda: xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=leaf/10, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=4),
     'CatBoost': lambda: cb.CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, random_seed=0, verbose=0, thread_count=4),
     'Neural network (2 x 32)': lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-2, early_stopping=True, max_iter=200, random_state=0))}
def r2(y, p, b): return 1-((y-p)**2).sum()/((y-b)**2).sum()
res = {}; rows = []; OOFS = {}
for CT, mtag in [('Max-Pressure', 'mp'), ('SAMP', 'samp'), ('PPO (800k steps, with upstream report)', 'ppo')]:
    t0 = time.time(); C = prep(CT); X = C[feat].values.astype(float); y = C.dco2.values; dd = C.day.values; st = (C.b_stop > 0).values; days = sorted(set(dd)); n = len(C)
    pred = np.empty(n); bp = np.empty(n)
    for d in days:
        te = dd == d; H = sga_fit(X[~te], y[~te], st[~te]); pred[te] = sga_pred(H, X[te], st[te]); bp[te] = y[~te].mean()
    OOFS[CT] = (pred, bp, C)
    M = pd.read_csv(f'xai_models_{mtag}.csv'); best = M.sort_values('r2', ascending=False).iloc[0]['model']; mk = eleven(n)[best]; Xb = X[:, [feat.index('b_timeloss')]] if best.startswith('Single') else X
    pb = np.empty(n)
    for d in days:
        te = dd == d; pb[te] = mk().fit(Xb[~te], y[~te]).predict(Xb[te])
    rng = np.random.default_rng(0); dayidx = {d: np.where(dd == d)[0] for d in days}; bs = []; bd = []
    for _ in range(2000):
        ix = np.concatenate([dayidx[d] for d in rng.choice(days, len(days))]); a = r2(y[ix], pred[ix], bp[ix]); b = r2(y[ix], pb[ix], bp[ix]); bs.append(a); bd.append(a-b)
    est = r2(y, pred, bp); estb = r2(y, pb, bp); dec = pd.qcut(pd.Series(pred).rank(method='first'), 10, labels=False).values
    # additivity and share between heads, final fit on all days
    H = sga_fit(X, y, st); full = sga_pred(H, X, st); chk = 0.0
    for s in (True, False):
        k = st == s; terms = H[s].eval_terms(X[k]); chk = max(chk, float(np.abs(H[s].predict(X[k]) - (H[s].intercept_ + terms.sum(1))).max()))
    mu = pd.Series(full).groupby(st).transform('mean').values; between = float(((mu - full.mean())**2).mean()/full.var())
    row = {'controller': CT, 'n': n, 'sga_r2': est, 'sga_r2_lo': float(np.quantile(bs, .025)), 'sga_r2_hi': float(np.quantile(bs, .975)), 'best_of_eleven': best, 'best_r2': estb, 'diff': est-estb, 'diff_lo': float(np.quantile(bd, .025)), 'diff_hi': float(np.quantile(bd, .975)),
           'top_decile_g': float(y[dec == 0].mean()), 'bottom_decile_g': float(y[dec == 9].mean()), 'additivity_max_abs_error': chk, 'share_variance_between_heads': between, 'spearman': float(spearmanr(pred, y)[0])}
    rows.append(row); print(row, f'{time.time()-t0:.0f}s', flush=True)
    # native shape functions of the two heads (fitted on all days)
    sh = {}
    for s, nm in ((True, 'stoppers'), (False, 'non_stoppers')):
        ex = H[s].explain_global().data(); sh[nm] = {'intercept': float(H[s].intercept_), 'terms': {f: {'importance': float(ex['scores'][i]) if i < len(ex['scores']) else None} for i, f in enumerate(ex['names'][:len(feat)])}}
        imp = pd.Series({ex['names'][i]: float(np.mean(np.abs(H[s].eval_terms(X[st == s])[:, i]))) for i in range(len(H[s].term_names_))}); sh[nm]['mean_abs_contribution'] = imp.sort_values(ascending=False).to_dict()
    json.dump(sh, open(f'xai_sga_heads_{mtag}.json', 'w'), indent=1)
pd.DataFrame(rows).to_csv('xai_sga_results.csv', index=False)
# transfer: SGA fitted on one controller (out-of-fold by day) against the effect of the others on the same vehicle-cells
key = ['sid', 'vid', 'cell_seed']; tr = []
names = list(OOFS)
for a in names:
    pa = OOFS[a][2][key].copy(); pa['pred'] = OOFS[a][0]
    for b in names:
        pb_ = OOFS[b][2][key + ['dco2']].copy(); m = pa.merge(pb_, on=key)
        tr.append({'model_fitted_on': a, 'effect_of': b, 'n': len(m), 'spearman': float(spearmanr(m.pred, m.dco2)[0])})
pd.DataFrame(tr).to_csv('xai_sga_transfer.csv', index=False); print(pd.DataFrame(tr).round(3).to_string()); print('DONE')
