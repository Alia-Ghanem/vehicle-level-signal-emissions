"""Analysis of the matched random-hold null controller (protocol_xai_v3_null_and_leakage.md, A.1-A.3). Day-cluster bootstrap (16 days, 5000 draws)."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
R = Path('/mnt/project-files/thesis'); PROC = R/'v3_outputs/processed'; TAB = R/'v3_outputs/tables'
rng = np.random.default_rng(0)
P = pd.read_parquet('xai_vehicle_pairs.parquet'); P['day'] = P.sid.str.rsplit('_', n=1).str[0]; P['st'] = P.b_stop > 0
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant == 'ml'][['sid', 'block']].drop_duplicates()
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=['sid', 'vid', 'seed', 'co2_g', 'timeLoss', 'stopped_s', 'plan', 'arm_in']); A = A[A.plan == 'actuated'].drop(columns='plan')
A['vid'] = A.vid.astype(str); P['vid'] = P.vid.astype(str)
files = sorted(glob.glob('null_controller/null_draw*_vehicles.csv.gz')); draws = []
status = P[['sid', 'vid', 'cell_seed', 'b_stop', 'st']].drop_duplicates(['sid', 'vid', 'cell_seed']).rename(columns={'cell_seed': 'seed'})
for f in files:
    V = pd.read_csv(f, usecols=['sid', 'vid', 'seed', 'test', 'draw', 'co2_g', 'timeLoss', 'stopped_s', 'block']); V['vid'] = V.vid.astype(str)
    V = V.merge(keys, on=['sid', 'block']); m = V.merge(A, on=['sid', 'vid', 'seed'], suffixes=('', '_a')); assert len(m) == len(V)
    m['dco2'] = m.co2_g-m.co2_g_a; m['ddelay'] = m.timeLoss-m.timeLoss_a; m['dstop'] = m.stopped_s-m.stopped_s_a
    m = m.merge(status, on=['sid', 'vid', 'seed']); m['day'] = m.sid.str.rsplit('_', n=1).str[0]; draws.append(m)
N = pd.concat(draws, ignore_index=True); nd = N.draw.nunique(); print('draws', nd, 'rows', len(N))
# restrict the null to the same vehicle-cells as the real analysis
k_real = P[['sid', 'vid', 'test', 'cell_seed']].rename(columns={'cell_seed': 'seed'}); N = N.merge(k_real, on=['sid', 'vid', 'test', 'seed'])
print('rows after matching to real set', len(N)/nd, 'real rows', len(P))
Rl = P.rename(columns={'cell_seed': 'seed', 'co2_g_a': 'co2_g_a'}).copy(); Rl['draw'] = -1
def day_tab(D):
    g = D.groupby(['day', 'st']).agg(d=('dco2', 'sum'), b=('co2_g_a', 'sum'), n=('dco2', 'size'), dd=('ddelay', 'sum'), ds=('dstop', 'sum')).unstack('st').fillna(0)
    return g
real_t = day_tab(Rl); null_t = sum(day_tab(N[N.draw == k]) for k in sorted(N.draw.unique()))/nd
def summ(g, idx):
    s = g.loc[idx].sum(); T = s['b'].sum(); n = s['n']
    return {'stoppers_pct_total': 100*s['d'][True]/T, 'non_pct_total': 100*s['d'][False]/T, 'net_pct': 100*s['d'].sum()/T,
            'g_stoppers': s['d'][True]/n[True], 'g_non': s['d'][False]/n[False], 'g_all': s['d'].sum()/n.sum(),
            'delay_stoppers': s['dd'][True]/n[True], 'delay_non': s['dd'][False]/n[False], 'delay_all': s['dd'].sum()/n.sum(),
            'stop_all': s['ds'].sum()/n.sum()}
days = real_t.index.values; B = 5000; idxs = [rng.choice(days, len(days)) for _ in range(B)]
est = {'real': pd.Series(summ(real_t, days)), 'null': pd.Series(summ(null_t, days))}; est['real_minus_null'] = est['real']-est['null']
bs = {'real': pd.DataFrame([summ(real_t, i) for i in idxs]), 'null': pd.DataFrame([summ(null_t, i) for i in idxs])}; bs['real_minus_null'] = bs['real']-bs['null']
tab = pd.concat({k: pd.DataFrame({'estimate': est[k], 'ci_low': bs[k].quantile(.025), 'ci_high': bs[k].quantile(.975)}) for k in est}, axis=1); tab.to_csv('xai_null_decomposition.csv'); print(tab.round(2).to_string())
# per draw spread of the null net effect
pdraw = pd.DataFrame([summ(day_tab(N[N.draw == k]), days) for k in sorted(N.draw.unique())]); pdraw.index = sorted(N.draw.unique()); pdraw.to_csv('xai_null_by_draw.csv'); print(pdraw[['stoppers_pct_total', 'non_pct_total', 'net_pct']].round(2))
# recording level: net % per recording, real vs null (mean of draws)
rr = P.groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False)
nn = N.groupby(['draw', 'sid']).apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False).groupby('sid').mean()
dif = (rr-nn).dropna(); dd = dif.groupby(dif.index.str.rsplit('_', n=1).str[0]).mean()
bm = [dd.loc[rng.choice(dd.index.values, len(dd))].mean() for _ in range(B)]
rec = {'real_mean_over_recordings': float(rr.mean()), 'null_mean_over_recordings': float(nn.mean()), 'diff_mean': float(dif.mean()), 'diff_day_ci': [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
       'share_recordings_gain_real': float((rr < 0).mean()), 'share_recordings_gain_null': float((nn < 0).mean()), 'share_recordings_real_better_than_null': float((dif < 0).mean()), 'n_recordings': int(len(dif))}
from scipy.stats import wilcoxon
rec['wilcoxon_p_real_vs_null'] = float(wilcoxon(dif).pvalue); print(rec)
# approach level for the null (mean over draws per vehicle-cell, then per approach as for the real run)
def approach_table(D):
    v = D.groupby(['sid', 'arm_in', 'vid']).agg(d=('dco2', 'mean'), b=('co2_g_a', 'mean')).reset_index()
    a = v.groupby(['sid', 'arm_in']).agg(m=('d', 'mean'), sd=('d', 'std'), n=('d', 'size'), tot=('d', 'sum'), btot=('b', 'sum')).reset_index(); a = a[a.n >= 30]
    a['t'] = a.m/(a.sd/np.sqrt(a.n)); a['pct'] = 100*a.tot/a.btot; return a
am = P[['sid', 'vid', 'arm_in']].drop_duplicates(['sid', 'vid']); Nm = N.drop(columns=[c for c in ['arm_in'] if c in N.columns]).merge(am, on=['sid', 'vid'])
Nv = Nm.groupby(['sid', 'vid', 'seed', 'test']).agg(dco2=('dco2', 'mean'), co2_g_a=('co2_g_a', 'first'), arm_in=('arm_in', 'first')).reset_index()
ap = {'real': approach_table(P), 'null': approach_table(Nv)}
def share(a): return {'n': int(len(a)), 'better': float((a.pct < 0).mean()), 'worse': float((a.pct > 0).mean()), 'sig_better': float((a.t < -1.96).mean()), 'sig_worse': float((a.t > 1.96).mean()), 'median_pct': float(a.pct.median()), 'p10': float(a.pct.quantile(.1)), 'p90': float(a.pct.quantile(.9))}
appr = {k: share(v) for k, v in ap.items()}; print(json.dumps(appr, indent=1))
# by test
bt = {}
for T in ['T1', 'T2', 'T3', 'T4']:
    r_ = P[P.test == T]; n_ = N[N.test == T]
    bt[T] = {'real_net': 100*r_.dco2.sum()/r_.co2_g_a.sum(), 'null_net': 100*n_.dco2.sum()/n_.co2_g_a.sum()}
json.dump({'recording_level': rec, 'approach_level': appr, 'by_test': bt, 'n_draws': int(nd)}, open('xai_null_extra.json', 'w'), indent=1); print(bt)

# ---------- additions after the referee check (2026-10-30): day-level contrast, sign test, per-draw counts, by city, coverage, hold statistics
from scipy.stats import binomtest
ex = json.load(open('xai_null_extra.json'))
dayd = dif.groupby(dif.index.str.rsplit('_', n=1).str[0]).mean(); bm2 = [dayd.loc[rng.choice(dayd.index.values, len(dayd))].mean() for _ in range(B)]
ex['day_level_contrast'] = {'mean_of_day_means': float(dayd.mean()), 'ci': [float(np.percentile(bm2, 2.5)), float(np.percentile(bm2, 97.5))], 'days_controller_better': int((dayd < 0).sum()), 'n_days': int(len(dayd)),
                            'sign_test_p': float(binomtest(int((dayd < 0).sum()), len(dayd), 0.5).pvalue)}
per = []
for k in sorted(N.draw.unique()):
    nk = N[N.draw == k].groupby('sid').apply(lambda x: 100*x.dco2.sum()/x.co2_g_a.sum(), include_groups=False)
    per.append({'draw': int(k), 'recordings_null_gain': int((nk < 0).sum()), 'recordings_controller_better': int((rr < nk).sum())})
ex['per_draw_recordings'] = per; ex['mean4_recordings_null_gain'] = int((nn < 0).sum()); ex['mean4_recordings_controller_better'] = int((rr < nn).sum())
city = dif.groupby(dif.index.str.split('/').str[0]).agg(['mean', 'size']); ex['by_city_diff'] = {c: {'mean': float(r['mean']), 'n': int(r['size'])} for c, r in city.iterrows()}
ex['null_coverage_of_real_vehicle_cells'] = float(len(N)/nd/len(P))
dd_ = []
for T in ['T1', 'T2', 'T3', 'T4']:
    for s_, f in [(0, f'06C_v3f_realistic_heldout_{T}_decisions.csv'), (1, f'06C_v3f_realistic_seedrep_{T}_s1_decisions.csv'), (2, f'06C_v3f_realistic_seedrep_{T}_s2_decisions.csv')]:
        d_ = pd.read_csv(TAB/f); d_ = d_[d_.seed == s_]; d_['test'] = T; dd_.append(d_)
RD = pd.concat(dd_); RD['over'] = RD.choice != 'actuated'; RD['hold'] = pd.to_numeric(RD.choice.str.extract(r'hold_(\d+)')[0], errors='coerce')
ND = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null_controller/null_draw*_decisions.csv'))])
ex['override_share'] = {'real_pooled': float(RD.over.mean()), 'null_pooled': float(ND.over.mean()),
                        'real_cell_mean': float(RD.groupby(['sid', 'test', 'seed']).over.mean().mean()), 'null_cell_mean': float(ND.groupby(['sid', 'test', 'seed', 'draw']).over.mean().mean())}
hl = RD.hold.dropna(); ex['hold_lengths_s'] = {'min': float(hl.min()), 'max': float(hl.max()), 'share': {str(int(k)): float(v) for k, v in hl.value_counts(normalize=True).sort_index().items()}}
json.dump(ex, open('xai_null_extra.json', 'w'), indent=1); print(json.dumps({k: ex[k] for k in ['day_level_contrast', 'per_draw_recordings', 'mean4_recordings_null_gain', 'mean4_recordings_controller_better', 'by_city_diff', 'null_coverage_of_real_vehicle_cells', 'override_share']}, indent=1)); print(ex['hold_lengths_s'])
