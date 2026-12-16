"""Shared definitions of the status-gated additive model (same settings as xai_sga.py)."""
import numpy as np, pandas as pd
from interpret.glassbox import ExplainableBoostingRegressor
feat = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed', 'heavy', 'car', 'arm_in', 'arm_share', 'cycle_s', 'veh_per_h']
def prep(CT):
    C0 = pd.read_parquet('xai_compare_pairs.parquet'); F = pd.read_csv('xai_features_A.csv')[['sid', 'cycle_s', 'veh_per_h']]
    C = C0[C0.ctrl == CT].reset_index(drop=True).merge(F, on='sid'); C['heavy'] = C.cls.isin(['truck', 'bus']).astype(float); C['car'] = (C.cls == 'car').astype(float)
    C['arm_share'] = C.groupby(['sid', 'cell_seed', 'arm_in']).vid.transform('size')/C.groupby(['sid', 'cell_seed']).vid.transform('size'); return C
def ebm(): return ExplainableBoostingRegressor(interactions=0, max_bins=64, learning_rate=0.03, max_rounds=2000, outer_bags=4, min_samples_leaf=100, random_state=0, n_jobs=4)
def fit_heads(CT):
    C = prep(CT); X = pd.DataFrame(C[feat].values.astype(float), columns=feat); y = C.dco2.values; st = (C.b_stop > 0).values
    return {s: ebm().fit(X[st == s], y[st == s]) for s in (True, False)}
