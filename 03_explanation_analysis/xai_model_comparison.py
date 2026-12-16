"""Predictors and explanation methods compared on the paired vehicle-level effect (leave-one-day-out); saved runs only."""
import sys, json, warnings, time
import numpy as np, pandas as pd, lightgbm as lgb, shap
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance
import xgboost as xgb, catboost as cb
from interpret.glassbox import ExplainableBoostingRegressor
warnings.filterwarnings('ignore')
CT = sys.argv[1]; tag = sys.argv[2]
C = pd.read_parquet('xai_compare_pairs.parquet'); C = C[C.ctrl == CT].reset_index(drop=True)
F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h']]; C = C.merge(F, on='sid')
C['heavy'] = C.cls.isin(['truck', 'bus']).astype(float); C['car'] = (C.cls == 'car').astype(float)
C['arm_share'] = C.groupby(['sid', 'cell_seed', 'arm_in']).vid.transform('size')/C.groupby(['sid', 'cell_seed']).vid.transform('size')
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']
X = C[feat].values.astype(float); y = C.dco2.values; dd = C.day.values; days = sorted(set(dd)); n = len(C); print(CT, n, flush=True)
leaf = max(50, n//150)
M = {'Single feature (baseline time loss, linear)': lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
     'Ridge regression': lambda: make_pipeline(StandardScaler(), Ridge(10.0)),
     'Decision tree (depth 3)': lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf, random_state=0),
     'Explainable boosting machine': lambda: ExplainableBoostingRegressor(interactions=0, outer_bags=4, max_rounds=300, random_state=0, n_jobs=4),
     'Random forest': lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf//2, max_features=0.6, n_jobs=4, random_state=0),
     'Extra trees': lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=leaf//2, max_features=0.8, n_jobs=4, random_state=0),
     'Histogram gradient boosting': lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=leaf, random_state=0),
     'LightGBM': lambda: lgb.LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=leaf, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=4),
     'XGBoost': lambda: xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, min_child_weight=leaf/10, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=4),
     'CatBoost': lambda: cb.CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, random_seed=0, verbose=0, thread_count=4),
     'Neural network (2 x 32)': lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-2, early_stopping=True, max_iter=200, random_state=0))}
cols1 = [feat.index('b_timeloss')]
rows = []; OOF = {}
for name, mk in M.items():
    t0 = time.time(); pred = np.empty(n); bp = np.empty(n); Xu = X[:, cols1] if name.startswith('Single') else X
    for d in days:
        te = dd == d; m = mk().fit(Xu[~te], y[~te]); pred[te] = m.predict(Xu[te]); bp[te] = y[~te].mean()
    OOF[name] = (pred, bp); print(name, round(time.time()-t0), flush=True)
def stats(pred, bp, idx):
    yy = y[idx]; pp = pred[idx]; b = bp[idx]; r2 = 1-((yy-pp)**2).sum()/((yy-b)**2).sum()
    dec = pd.qcut(pd.Series(pp).rank(method='first'), 10, labels=False).values
    return r2, yy[dec == 0].mean(), yy[dec == 9].mean(), float(np.corrcoef(pp, yy)[0, 1])
rng = np.random.default_rng(0); dayidx = {d: np.where(dd == d)[0] for d in days}
for name, (pred, bp) in OOF.items():
    est = stats(pred, bp, np.arange(n)); bs = np.array([stats(pred, bp, np.concatenate([dayidx[d] for d in rng.choice(days, len(days))]))[0] for _ in range(300)])
    rows.append({'model': name, 'r2': est[0], 'r2_lo': np.quantile(bs, .025), 'r2_hi': np.quantile(bs, .975), 'top_decile_g': est[1], 'bottom_decile_g': est[2], 'corr': est[3]})
R = pd.DataFrame(rows); R.to_csv(f'xai_models_{tag}.csv', index=False); print(R.round(3).to_string(), flush=True)
# explanation methods: importances of the ten features from each model (fit on all days) by permutation on a sample, plus SHAP for LightGBM and native EBM terms
sub = rng.choice(n, min(8000, n), replace=False); imp = {}
for name in ['Ridge regression', 'Decision tree (depth 3)', 'Explainable boosting machine', 'Random forest', 'Histogram gradient boosting', 'LightGBM', 'XGBoost', 'CatBoost', 'Neural network (2 x 32)']:
    m = M[name]().fit(X, y); pi = permutation_importance(m, X[sub], y[sub], n_repeats=3, random_state=0, scoring='neg_mean_squared_error', n_jobs=1)
    imp[name+' (permutation)'] = pd.Series(pi.importances_mean, index=feat)
    if name == 'LightGBM': imp['LightGBM (TreeSHAP)'] = pd.Series(np.abs(shap.TreeExplainer(m).shap_values(X[sub])).mean(0), index=feat)
    if name == 'Explainable boosting machine':
        ex = m.explain_global().data(); imp['EBM (native term importance)'] = pd.Series(np.asarray(ex['scores'][:len(feat)], float), index=feat)
I = pd.DataFrame(imp); I.to_csv(f'xai_importances_{tag}.csv'); print(I.round(3).to_string())
B4 = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed']
share = {k: float(I[k].clip(lower=0)[B4].sum()/I[k].clip(lower=0).sum()) for k in I.columns}
ref = I['LightGBM (TreeSHAP)']; out = {k: float(spearmanr(ref, I[k])[0]) for k in I.columns}
top2 = {k: list(I[k].sort_values(ascending=False).index[:2]) for k in I.columns}
json.dump({'spearman_vs_treeshap': out, 'top2': top2, 'baseline_experience_share': share}, open(f'xai_importance_agreement_{tag}.json', 'w'), indent=1); print(json.dumps({'spearman': out, 'share': share}, indent=1)); print('DONE')
