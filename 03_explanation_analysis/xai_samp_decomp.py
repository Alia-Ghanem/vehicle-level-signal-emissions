"""SAMP against actuated control and against Max-Pressure on the same vehicle-cells: decomposition with day-level bootstrap (5,000 draws, same draws for both controllers)."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng = np.random.default_rng(0)
C = pd.read_parquet('xai_compare_pairs.parquet'); C['day'] = C.sid.str.rsplit('_', n=1).str[0]; C['st'] = C.b_stop > 0
D = {c: C[C.ctrl == c] for c in ['Max-Pressure', 'Advanced-MP', 'SAMP']}
def dec(X): return X.groupby(['day', 'st']).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum')).unstack('st').fillna(0)
G = {c: dec(X) for c, X in D.items()}; days = G['SAMP'].index.values
def summ(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum(); gain = -100*s['d'][True]/T; cost = 100*s['d'][False]/T
    return {'share_stoppers': s['n'][True]/s['n'].sum(), 'stoppers_pct': 100*s['d'][True]/T, 'non_pct': cost, 'net_pct': 100*s['d'].sum()/T, 'ratio': gain/cost if cost > 0 else np.nan,
            'delay_all': s['dd'].sum()/s['n'].sum(), 'delay_stoppers': s['dd'][True]/s['n'][True], 'delay_non': s['dd'][False]/s['n'][False]}
draws = [rng.choice(days, len(days)) for _ in range(5000)]
est = {c: summ(G[c], days) for c in G}; bs = {c: pd.DataFrame([summ(G[c], ix) for ix in draws]) for c in G}
rows = []
for c in G:
    r = {'controller': c}
    for k, v in est[c].items(): r[k] = v; r[k+'_lo'] = bs[c][k].quantile(.025); r[k+'_hi'] = bs[c][k].quantile(.975)
    X = D[c]; rr = X.groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False); r['recordings_with_gain'] = float((rr < 0).mean()); r['recordings_mean_pct'] = float(rr.mean()); rows.append(r)
for ref in ['Max-Pressure', 'Advanced-MP']:
    diff = {'controller': f'SAMP minus {ref}'}
    for k in ['stoppers_pct', 'non_pct', 'net_pct', 'ratio', 'delay_all', 'delay_stoppers', 'delay_non']:
        d = bs['SAMP'][k]-bs[ref][k]; diff[k] = est['SAMP'][k]-est[ref][k]; diff[k+'_lo'] = d.quantile(.025); diff[k+'_hi'] = d.quantile(.975)
    a = D['SAMP'].groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False); b = D[ref].groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False)
    diff['recording_level_wilcoxon_p'] = float(wilcoxon(a.values-b.reindex(a.index).values).pvalue); diff['recordings_samp_better'] = float((a < b.reindex(a.index)).mean()); rows.append(diff)
out = pd.DataFrame(rows); out.to_csv('xai_samp_controllers.csv', index=False)
by_seed = []
for c in D:
    for s in (0, 1, 2):
        X = D[c][D[c].cell_seed == s]; T = X.co2_g_a.sum(); by_seed.append({'controller': c, 'seed': s, 'net_pct': 100*X.dco2.sum()/T, 'stoppers_pct': 100*X.dco2[X.st].sum()/T, 'non_pct': 100*X.dco2[~X.st].sum()/T})
pd.DataFrame(by_seed).to_csv('xai_samp_by_seed.csv', index=False)
pd.set_option('display.width', 250); print(out.round(2).T.to_string()); print(pd.DataFrame(by_seed).round(2).to_string())
