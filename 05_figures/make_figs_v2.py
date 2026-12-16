"""Figures of the independent version: controllers (Fig. 4), models and explanation methods (Fig. 7); others are drawn after the pipeline finishes."""
import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, TE, LB = '#0072B2', '#D55E00', '#555555', '#009E73', '#9DB7CC'
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(f'figures/{name}.pdf', bbox_inches='tight'); plt.close(fig)
which = sys.argv[1:] or ['controllers', 'models']
if 'controllers' in which:
    D = pd.read_csv('xai_compare_controllers.csv'); D = D[~D.controller.str.startswith('Twin')].reset_index(drop=True)
    lab = ['Max-\nPressure', 'PPO\nlocal\n275k', 'PPO\nlook-ahead\n275k', 'PPO\nlook-ahead\n800k']
    order = ['Max-Pressure', 'PPO (275k steps, local detectors)', 'PPO (275k steps, with upstream report)', 'PPO (800k steps, with upstream report)']; D = D.set_index('controller').loc[order]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.55, 1]})
    x = np.arange(4); w = 0.26
    for k, (col, c, nm) in enumerate([('stoppers_pct', BL, 'baseline stoppers'), ('non_pct', OR, 'baseline non-stoppers'), ('net_pct', GR, 'net')]):
        v = D[col].values; lo = D[col+'_lo'].values; hi = D[col+'_hi'].values
        a1.bar(x+(k-1)*w, v, w*0.92, color=c, label=nm, zorder=2); a1.errorbar(x+(k-1)*w, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2, lw=0.7, zorder=3)
    a1.axhspan(-1.6, 1.6, color='#DDDDDD', alpha=0.6, zorder=0, lw=0, label='placebo band (\u00b11.6%)')
    a1.axhline(0, color='black', lw=0.6); a1.set_xticks(x); a1.set_xticklabels(lab, fontsize=7.4); a1.set_ylabel('Change in CO$_2$ (% of total baseline CO$_2$)')
    a1.legend(frameon=False, fontsize=7, loc='upper left', ncol=1); a1.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]
    for i, g in enumerate(D.recordings_with_co2_gain.values): a1.text(i, -17.6, f'{100*g:.0f}%', ha='center', fontsize=7.4, color=TE, fontweight='bold')
    a1.text(-0.55, -15.0, 'recordings with a CO$_2$ gain:', fontsize=6.8, color=TE, ha='left'); a1.set_ylim(-19, 27)
    v = D.delay_all.values; lo = D.delay_all_lo.values; hi = D.delay_all_hi.values
    a2.bar(x, v, 0.55, color=['#BBBBBB' if q > 0 else TE for q in v], zorder=2); a2.errorbar(x, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2, lw=0.7, zorder=3)
    a2.axhline(0, color='black', lw=0.6); a2.set_xticks(x); a2.set_xticklabels(lab, fontsize=7.4); a2.set_ylabel('Delay change per vehicle (s)'); a2.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    a1.text(-0.2, 1.03, '(a)', transform=a1.transAxes, fontweight='bold'); a2.text(-0.28, 1.03, '(b)', transform=a2.transAxes, fontweight='bold')
    fig.tight_layout(); save(fig, 'xai_v2_fig_controllers')
if 'models' in which:
    M = pd.read_csv('xai_models_mp.csv').sort_values('r2').reset_index(drop=True); nc = json.load(open('xai_pipe_mp.json'))['noise_corr_across_seeds'] if __import__('os').path.exists('xai_pipe_mp.json') else 0.46
    I = pd.read_csv('xai_importances_mp.csv', index_col=0).clip(lower=0); I = I/I.sum()
    cols = {'b_stop': 'baseline stop probability', 'b_stopped_s': 'baseline stopped time', 'b_timeloss': 'baseline time loss', 'b_speed': 'baseline speed'}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={'width_ratios': [1, 1.25]})
    short = {'Single feature (baseline time loss, linear)': 'One feature (time loss, linear)', 'Explainable boosting machine': 'Explainable boosting (EBM)', 'Histogram gradient boosting': 'Hist. gradient boosting', 'Neural network (2 x 32)': 'Neural network (2 x 32)'}
    yy = np.arange(len(M)); a1.hlines(yy, M.r2_lo, M.r2_hi, color=LB, lw=2.2, zorder=2); a1.plot(M.r2, yy, 'o', color=BL, ms=4.5, zorder=3)
    a1.set_yticks(yy); a1.set_yticklabels([short.get(m, m) for m in M.model], fontsize=7.4); a1.set_xlabel('Leave-one-day-out R$^2$ (95% CI over days)')
    a1.axvline(0, color='black', lw=0.6); a1.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]; a1.set_xlim(-0.02, 0.28)
    a1.text(0.275, -0.9, f'noise ceiling ≈ {nc:.2f}\n(cross-seed correlation)', fontsize=6.8, color=GR, ha='right', va='top', style='italic'); a1.set_ylim(-1.8, len(M)-0.4)
    order = ['LightGBM (TreeSHAP)', 'EBM (native term importance)', 'Explainable boosting machine (permutation)', 'Decision tree (depth 3) (permutation)', 'Ridge regression (permutation)', 'Random forest (permutation)', 'Histogram gradient boosting (permutation)',
             'LightGBM (permutation)', 'XGBoost (permutation)', 'CatBoost (permutation)', 'Neural network (2 x 32) (permutation)']
    nm = {'LightGBM (TreeSHAP)': 'LightGBM, TreeSHAP', 'EBM (native term importance)': 'EBM, native', 'Explainable boosting machine (permutation)': 'EBM, permutation', 'Decision tree (depth 3) (permutation)': 'Tree, permutation', 'Ridge regression (permutation)': 'Ridge, permutation',
          'Random forest (permutation)': 'Random forest, perm.', 'Histogram gradient boosting (permutation)': 'Hist. GB, perm.', 'LightGBM (permutation)': 'LightGBM, perm.', 'XGBoost (permutation)': 'XGBoost, perm.', 'CatBoost (permutation)': 'CatBoost, perm.', 'Neural network (2 x 32) (permutation)': 'Neural net, perm.'}
    I = I[order]; left = np.zeros(len(order)); y2 = np.arange(len(order))[::-1]; pal = [OR, BL, TE, '#CC79A7']
    for (c, lb), col in zip(cols.items(), pal):
        a2.barh(y2, I.loc[c].values, left=left, color=col, height=0.7, label=lb, zorder=2); left += I.loc[c].values
    a2.barh(y2, 1-left, left=left, color='#CCCCCC', height=0.7, label='all other features', zorder=2)
    a2.set_yticks(y2); a2.set_yticklabels([nm[o] for o in order], fontsize=7.4); a2.set_xlim(0, 1); a2.set_xlabel('Share of importance'); a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.legend(frameon=False, fontsize=6.6, loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=3); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    a1.text(-0.62, 1.03, '(a)', transform=a1.transAxes, fontweight='bold'); a2.text(-0.33, 1.03, '(b)', transform=a2.transAxes, fontweight='bold')
    fig.tight_layout(); save(fig, 'xai_v2_fig_models')
if 'approach' in which:
    Pb = pd.read_csv('xai_pipe_mp_approach_level.csv').sort_values('pct').reset_index(drop=True); fig, ax = plt.subplots(figsize=(3.7, 2.9))
    cl = [BL if (p < 0 and t < -1.96) else LB if p < 0 else OR if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
    ax.bar(Pb.index, Pb.pct, color=cl, width=0.9, zorder=2); ax.axhline(0, color='black', lw=0.6); ax.set_xlabel('Approaches, ordered by effect (n = %d)' % len(Pb)); ax.set_ylabel('Change in CO$_2$ of the approach (%)')
    ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    w = (Pb.pct > 0).mean(); sb = (Pb.t < -1.96).mean(); sw = (Pb.t > 1.96).mean()
    ax.text(0.04, 0.96, f'lower CO$_2$: {100*(1-w):.0f}% ({100*sb:.0f}% clearly)', transform=ax.transAxes, color=BL, fontsize=8, va='top', fontweight='bold')
    ax.text(0.96, 0.05, f'higher CO$_2$: {100*w:.0f}% ({100*sw:.0f}% clearly)', transform=ax.transAxes, color=OR, fontsize=8, ha='right', fontweight='bold'); save(fig, 'xai_v2_fig_approaches')
if 'rank' in which:
    lift = pd.read_csv('xai_pipe_mp_vehicle_lift.csv'); sh = json.load(open('xai_pipe_mp_shap.json'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.05]})
    a1.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=4, lw=0.9, label='predicted'); a1.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=4, lw=1.1, label='observed')
    a1.axhline(0, color='black', lw=0.6); a1.set_xlabel('Decile of predicted effect (1 = largest predicted saving)'); a1.set_ylabel('Mean CO$_2$ change per vehicle (g)')
    a1.legend(frameon=False, fontsize=8); a1.grid(lw=0.3, alpha=0.5); [a1.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    names = {'b_timeloss': 'Baseline time loss', 'b_stop': 'Baseline stop probability', 'veh_per_h': 'Recording demand (veh/h)', 'arm_share': 'Approach share of demand', 'b_stopped_s': 'Baseline stopped time', 'b_speed': 'Baseline speed', 'cycle_s': 'Cycle length', 'arm_in': 'Approach index'}
    r = pd.Series(sh['rank']).head(8)[::-1]; top = [k for k in r.index if k in ('b_timeloss', 'b_stop', 'b_stopped_s')]
    a2.barh([names.get(k, k) for k in r.index], r.values, color=[BL if k in top else LB for k in r.index], zorder=2); a2.set_xlabel('Mean |SHAP| (g CO$_2$ per vehicle)')
    a2.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    a1.text(-0.18, 1.04, '(a)', transform=a1.transAxes, fontweight='bold'); a2.text(-0.62, 1.04, '(b)', transform=a2.transAxes, fontweight='bold'); fig.tight_layout(); save(fig, 'xai_v2_fig_ranking_shap')
if 'rule' in which:
    from sklearn.tree import DecisionTreeRegressor, plot_tree
    C = pd.read_parquet('xai_compare_pairs.parquet'); P = C[C.ctrl == 'Max-Pressure']; n = len(P); leaf = max(50, n//150)
    tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf*3, random_state=0).fit(P[['b_timeloss', 'b_stop']].values, P.dco2.values)
    import re
    from matplotlib.colors import to_rgb
    fig, ax = plt.subplots(figsize=(7.4, 3.5)); plot_tree(tr, feature_names=['baseline time loss (s)', 'baseline stop prob.'], filled=True, impurity=False, proportion=True, precision=2, rounded=True, fontsize=7, ax=ax, node_ids=False)
    for t_ in ax.texts:
        tx = t_.get_text()
        if 'value' not in tx and 'samples' not in tx: continue
        v = float(re.search(r'value = (-?[\d.]+)', tx).group(1)); sh = re.search(r'samples = ([\d.]+)%', tx).group(1); cond = tx.split('\n')[0] if '<=' in tx else ''
        t_.set_text((cond+'\n'+f'{sh}% of vehicles' if cond else f'{sh}% of veh.')+f'\nmean {v:+.1f} g'.replace('-', '\u2212'))
        bp = t_.get_bbox_patch(); a = min(1, abs(v)/14); base = np.array(to_rgb(BL if v < 0 else OR)); bp.set_facecolor(tuple(1-(1-base)*(0.15+0.75*a))); bp.set_edgecolor('#555555')
    save(fig, 'xai_v2_fig_rule')
print('ok')
