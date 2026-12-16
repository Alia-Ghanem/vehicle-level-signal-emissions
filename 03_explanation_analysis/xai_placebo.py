"""Placebo for analysis 1: pair actuated seed s' with actuated seed s (no controller), baseline status from the third seed."""
import numpy as np, pandas as pd, itertools
from pathlib import Path
R = Path('/mnt/project-files/thesis/v3_outputs/processed')
P = pd.read_parquet('xai_vehicle_pairs.parquet')[['sid', 'vid']].drop_duplicates()
A = pd.read_csv(R/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'co2_g', 'stopped_s', 'plan']); A = A[A.plan == 'actuated']
A = A.merge(P, on=['sid', 'vid']); rng = np.random.default_rng(1); rows = []
for ref, alt, third in [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (2, 1, 0), (0, 2, 1)]:
    a = A[A.seed == ref].set_index(['sid', 'vid']); b = A[A.seed == alt].set_index(['sid', 'vid']); c = A[A.seed == third].set_index(['sid', 'vid'])
    d = pd.DataFrame({'d': (b.co2_g-a.co2_g), 'base': a.co2_g, 'stop': (c.stopped_s > 0)}).dropna().reset_index()
    rt = d.groupby('sid').apply(lambda g: pd.Series({'gain': g.loc[g.stop, 'd'].sum(), 'cost': g.loc[~g.stop, 'd'].sum(), 'net': g.d.sum(), 'base': g.base.sum()}), include_groups=False)
    rows.append(rt.sum()/rt.base.sum()*100)
Pl = pd.DataFrame(rows, columns=['gain', 'cost', 'net']); print(Pl.round(3)); print(Pl.mean().round(3))
Pl.mean().to_frame('placebo_mean_%').to_csv('xai_placebo.csv')
