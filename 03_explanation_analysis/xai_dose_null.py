import json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
exec(open('xai_dose.py').read().split("files = sorted")[0])   # real part: P, D, ov, real, corr_boot, out
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'co2_g', 'plan']); A = A[A.plan == 'actuated'].drop(columns='plan'); A['vid'] = A.vid.astype(str)
status = P[['sid', 'vid', 'cell_seed', 'st']].drop_duplicates(['sid', 'vid', 'cell_seed']).rename(columns={'cell_seed': 'seed'})
rows = []
for f in sorted(glob.glob('null_controller/null_draw*_vehicles.csv.gz')):
    V = pd.read_csv(f, usecols=['sid', 'vid', 'seed', 'test', 'draw', 'co2_g', 'block']); V['vid'] = V.vid.astype(str); V = V.merge(keys, on=['sid', 'block']).merge(A, on=['sid', 'vid', 'seed'], suffixes=('', '_a')).merge(status, on=['sid', 'vid', 'seed'])
    V['dco2'] = V.co2_g-V.co2_g_a; V = V.rename(columns={'seed': 'cell_seed'})
    g = V.groupby(['sid', 'test', 'cell_seed', 'draw']).apply(lambda x: pd.Series({'net': 100*x.dco2.sum()/x.co2_g_a.sum(), 'stop_pct': 100*x.dco2[x.st].sum()/x.co2_g_a.sum(), 'non_pct': 100*x.dco2[~x.st].sum()/x.co2_g_a.sum()}), include_groups=False).reset_index(); rows.append(g)
Nc = pd.concat(rows).groupby(['sid', 'test', 'cell_seed']).mean(numeric_only=True).drop(columns='draw').reset_index()
ND = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null_controller/null_draw*_decisions.csv'))]).groupby(['sid', 'test', 'seed', 'draw']).over.mean().reset_index().groupby(['sid', 'test', 'seed']).over.mean().rename('over_share').reset_index().rename(columns={'seed': 'cell_seed'})
nul = Nc.merge(ND, on=['sid', 'test', 'cell_seed']); nul['day'] = nul.sid.str.rsplit('_', n=1).str[0]
res = {'real': {c: corr_boot(real, c) for c in ['net', 'stop_pct', 'non_pct']}, 'null': {c: corr_boot(nul, c) for c in ['net', 'stop_pct', 'non_pct']}, 'n_cells': int(len(real))}
json.dump(res, open('xai_dose.json', 'w'), indent=1); print(json.dumps(res, indent=1))
