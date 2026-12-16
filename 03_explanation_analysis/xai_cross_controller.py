"""Do the same vehicles gain and pay under different controllers? Per-vehicle effect averaged over seeds, rank correlation across controllers; Max-Pressure model (leave-one-day-out) applied to the other controllers."""
import warnings, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
C = pd.read_parquet('xai_compare_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h']]; C = C.merge(F, on='sid')
short = {'Max-Pressure': 'MP', 'PPO (275k steps, local detectors)': 'PPO-local', 'PPO (275k steps, with upstream report)': 'PPO-look275', 'PPO (800k steps, with upstream report)': 'PPO-look800'}
C['c'] = C.ctrl.map(short)
W = C.groupby(['sid', 'vid', 'c']).dco2.mean().unstack('c'); W = W.dropna()
print(len(W)); R = W.corr(method='spearman').round(3); print(R); R.to_csv('xai_cross_controller_spearman.csv')
# Max-Pressure model out of fold, applied to the other controllers' effects on the same vehicle-cells
C['heavy'] = C.cls.isin(['truck', 'bus']).astype(float); C['car'] = (C.cls == 'car').astype(float)
C['arm_share'] = C.groupby(['ctrl', 'sid', 'cell_seed', 'arm_in']).vid.transform('size')/C.groupby(['ctrl', 'sid', 'cell_seed']).vid.transform('size')
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']
M = C[C.c == 'MP'].reset_index(drop=True); n = len(M); leaf = max(50, n//150)
prm = dict(n_estimators=300, num_leaves=15, learning_rate=0.05, min_child_samples=leaf, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=2)
days = sorted(M.day.unique()); M['pred'] = np.nan
for d in days:
    te = M.day == d; m = lgb.LGBMRegressor(**prm).fit(M.loc[~te, feat].values.astype(float), M.dco2[~te].values); M.loc[te, 'pred'] = m.predict(M.loc[te, feat].values.astype(float))
rows = []
for c in ['MP', 'PPO-local', 'PPO-look275', 'PPO-look800']:
    D = C[C.c == c].merge(M[['sid', 'vid', 'cell_seed', 'pred']], on=['sid', 'vid', 'cell_seed']); dec = pd.qcut(D.pred.rank(method='first'), 10, labels=False)
    rows.append({'controller': c, 'n': len(D), 'spearman_pred_vs_effect': float(spearmanr(D.pred, D.dco2)[0]), 'top_decile_mean_g': float(D.dco2[dec == 0].mean()), 'bottom_decile_mean_g': float(D.dco2[dec == 9].mean()), 'overall_mean_g': float(D.dco2.mean())})
T = pd.DataFrame(rows); T.to_csv('xai_cross_controller_transfer.csv', index=False); print(T.round(3).to_string())
