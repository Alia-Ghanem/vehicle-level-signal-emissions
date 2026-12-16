"""Dose-response: share of green onsets overridden vs the per-cell CO2 change, real controller and matched null (extra analysis, reported as run)."""
import json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
TAB = Path('/mnt/project-files/thesis/v3_outputs/tables'); rng = np.random.default_rng(0)
P = pd.read_parquet('xai_vehicle_pairs.parquet'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; P['st'] = P.b_stop > 0; P['vid'] = P.vid.astype(str)
D = []
for T in ['T1', 'T2', 'T3', 'T4']:
    for s, f in [(0, f'06C_v3f_realistic_heldout_{T}_decisions.csv'), (1, f'06C_v3f_realistic_seedrep_{T}_s1_decisions.csv'), (2, f'06C_v3f_realistic_seedrep_{T}_s2_decisions.csv')]:
        d = pd.read_csv(TAB/f); d = d[d.seed == s]; d['test'] = T; D.append(d)
D = pd.concat(D); D['over'] = D.choice != 'actuated'
ov = D.groupby(['sid', 'test', 'seed']).over.agg(over_share='mean', n_dec='size').reset_index().rename(columns={'seed': 'cell_seed'})
def cell_stats(X, seedcol):
    g = X.groupby(['sid', 'test', seedcol]); r = g.apply(lambda x: pd.Series({'net': 100*x.dco2.sum()/x.co2_g_a.sum(),
        'stop_pct': 100*x.dco2[x.st].sum()/x.co2_g_a.sum(), 'non_pct': 100*x.dco2[~x.st].sum()/x.co2_g_a.sum()}), include_groups=False).reset_index(); return r.rename(columns={seedcol: 'cell_seed'})
real = cell_stats(P, 'cell_seed').merge(ov, on=['sid', 'test', 'cell_seed']); real['day'] = real.sid.str.rsplit('_', n=1).str[0]
out = {}
def corr_boot(df, col, B=2000):
    r0 = spearmanr(df.over_share, df[col]).statistic; days = df.day.unique(); parts = {d: df[df.day == d] for d in days}
    bs = [spearmanr(*(lambda z: (z.over_share, z[col]))(pd.concat([parts[d] for d in rng.choice(days, len(days))]))).statistic for _ in range(B)]
    return {'rho': float(r0), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
for c in ['net', 'stop_pct', 'non_pct']: out['real_'+c] = corr_boot(real, c)
files = sorted(glob.glob('null_controller/null_draw*_decisions.csv'))
if files:
    ND = pd.concat([pd.read_csv(f) for f in files]); nov = ND.groupby(['sid', 'test', 'seed', 'draw']).over.mean().reset_index().groupby(['sid', 'test', 'seed']).over.mean().rename('over_share').reset_index().rename(columns={'seed': 'cell_seed'})
    out['null_mean_override_share'] = float(nov.over_share.mean()); out['real_mean_override_share'] = float(ov.over_share.mean())
    # null per-cell net from the null vehicle files
    from importlib import util
    import sys; sys.path.insert(0, '.')
out['n_cells'] = int(len(real)); json.dump(out, open('xai_dose.json', 'w'), indent=1); print(json.dumps(out, indent=1)); real.to_csv('xai_dose_cells.csv', index=False)
