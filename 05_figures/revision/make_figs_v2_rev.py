"""Figs. 5, 6, 7 and 8 (revision for Scientific Reports): same data and statistics as make_figs_v2.py, drawn at the printed width with 8.5-10 pt fonts
and hatches so that the groups stay distinct in grayscale print."""
import json, sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'hatch.linewidth': 0.8})
BL, OR, GR, TE, LB = '#0072B2', '#D55E00', '#555555', '#009E73', '#9DB7CC'
os.makedirs('figures', exist_ok=True)
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
which = sys.argv[1:] or ['controllers', 'models', 'approach', 'rank']
if 'controllers' in which:
    D = pd.read_csv('xai_compare_controllers.csv'); D = D[~D.controller.str.startswith('Twin')].reset_index(drop=True)
    lab = ['Max-\nPressure', 'PPO local\n275k', 'PPO look-\nahead 275k', 'PPO look-\nahead 800k']
    order = ['Max-Pressure', 'PPO (275k steps, local detectors)', 'PPO (275k steps, with upstream report)', 'PPO (800k steps, with upstream report)']; D = D.set_index('controller').loc[order]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 6.2), gridspec_kw={'height_ratios': [1.35, 1]})
    x = np.arange(4); w = 0.26
    sty = [('stoppers_pct', BL, '', 'baseline stoppers'), ('non_pct', 'white', '////', 'baseline non-stoppers'), ('net_pct', GR, '..', 'net')]
    for k, (col, c, hat, nm) in enumerate(sty):
        v = D[col].values; lo = D[col+'_lo'].values; hi = D[col+'_hi'].values
        a1.bar(x+(k-1)*w, v, w*0.92, color=c, hatch=hat, edgecolor=OR if hat == '////' else 'black', lw=0.7, label=nm, zorder=2)
        a1.errorbar(x+(k-1)*w, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.2, lw=0.8, zorder=3)
    a1.axhspan(-1.6, 1.6, color='#DDDDDD', alpha=0.6, zorder=0, lw=0, label='placebo band (±1.6%)')
    a1.axhline(0, color='black', lw=0.7); a1.set_xticks(x); a1.set_xticklabels(lab); a1.set_ylabel('Change in CO$_2$\n(% of total baseline CO$_2$)')
    a1.legend(frameon=False, fontsize=9, loc='upper left', ncol=2, columnspacing=1.2, handleheight=1.0); a1.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]
    for i, g in enumerate(D.recordings_with_co2_gain.values): a1.text(i, -18.2, f'{100*g:.0f}%', ha='center', fontsize=9.5, color=TE, fontweight='bold')
    a1.text(-0.45, -15.2, 'recordings with a CO$_2$ gain:', fontsize=9, color=TE, ha='left'); a1.set_ylim(-20, 46)
    v = D.delay_all.values; lo = D.delay_all_lo.values; hi = D.delay_all_hi.values
    a2.bar(x, v, 0.5, color=['white' if q > 0 else TE for q in v], hatch='', edgecolor='black', lw=0.7, zorder=2); a2.errorbar(x, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.2, lw=0.8, zorder=3)
    a2.axhline(0, color='black', lw=0.7); a2.set_xticks(x); a2.set_xticklabels(lab); a2.set_ylabel('Delay change per vehicle (s)'); a2.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    for i, q in enumerate(v): a2.text(i+0.29, q, f'{q:+.2f} s'.replace('-', '−'), va='center', ha='left', fontsize=8.5)
    a1.text(-0.12, 1.03, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.12, 1.03, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(h_pad=1.5)
    # Shows: Fig. 5: (a) grouped bars of CO2 change for baseline stoppers, non-stoppers and net for Max-Pressure and three PPO agents; (b) delay change per vehicle.
    # Methods:
    # 1. Paired vehicle-level change (controller minus actuated control) on the 39 held-out recordings, seeds 0-2, from xai_compare_controllers.csv.
    # 2. Stopper status from the two other actuated seeds; values in % of the total baseline CO2.
    # 3. Error bars: 95% day-level bootstrap intervals (16 days); grey band: range of the actuated-versus-actuated placebo.
    save(fig, 'xai_v2_fig_controllers_rev')
if 'models' in which:
    M = pd.read_csv('xai_models_mp.csv').sort_values('r2').reset_index(drop=True); nc = json.load(open('xai_pipe_mp.json'))['noise_corr_across_seeds'] if os.path.exists('xai_pipe_mp.json') else 0.46
    I = pd.read_csv('xai_importances_mp.csv', index_col=0).clip(lower=0); I = I/I.sum()
    cols = {'b_stop': 'baseline stop probability', 'b_stopped_s': 'baseline stopped time', 'b_timeloss': 'baseline time loss', 'b_speed': 'baseline speed'}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 7.6), gridspec_kw={'height_ratios': [1, 1.15]})
    short = {'Single feature (baseline time loss, linear)': 'One feature (time loss, linear)', 'Explainable boosting machine': 'Explainable boosting (EBM)', 'Histogram gradient boosting': 'Hist. gradient boosting', 'Neural network (2 x 32)': 'Neural network (2 x 32)'}
    yy = np.arange(len(M)); a1.hlines(yy, M.r2_lo, M.r2_hi, color=LB, lw=2.6, zorder=2); a1.plot(M.r2, yy, 'o', color=BL, ms=5, zorder=3)
    for yv, r in zip(yy, M.r2): a1.text(0.268, yv, f'{r:.3f}', va='center', ha='left', fontsize=8.5)
    a1.set_yticks(yy); a1.set_yticklabels([short.get(m, m) for m in M.model]); a1.set_xlabel('Leave-one-day-out R$^2$ (95% CI over days)')
    a1.axvline(0, color='black', lw=0.7); a1.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]; a1.set_xlim(-0.02, 0.30)
    a1.text(0.262, -0.9, f'noise ceiling ≈ {nc:.2f} (cross-seed correlation)', fontsize=9, color=GR, ha='right', va='top', style='italic'); a1.set_ylim(-1.8, len(M)-0.4)
    order = ['LightGBM (TreeSHAP)', 'EBM (native term importance)', 'Explainable boosting machine (permutation)', 'Decision tree (depth 3) (permutation)', 'Ridge regression (permutation)', 'Random forest (permutation)', 'Histogram gradient boosting (permutation)',
             'LightGBM (permutation)', 'XGBoost (permutation)', 'CatBoost (permutation)', 'Neural network (2 x 32) (permutation)']
    nm = {'LightGBM (TreeSHAP)': 'LightGBM, TreeSHAP', 'EBM (native term importance)': 'EBM, native', 'Explainable boosting machine (permutation)': 'EBM, permutation', 'Decision tree (depth 3) (permutation)': 'Tree, permutation', 'Ridge regression (permutation)': 'Ridge, permutation',
          'Random forest (permutation)': 'Random forest, perm.', 'Histogram gradient boosting (permutation)': 'Hist. GB, perm.', 'LightGBM (permutation)': 'LightGBM, perm.', 'XGBoost (permutation)': 'XGBoost, perm.', 'CatBoost (permutation)': 'CatBoost, perm.', 'Neural network (2 x 32) (permutation)': 'Neural net, perm.'}
    I = I[order]; left = np.zeros(len(order)); y2 = np.arange(len(order))[::-1]
    pal = [(OR, ''), (BL, '////'), (TE, '..'), ('#CC79A7', 'xx')]
    for (c, lb), (col, hat) in zip(cols.items(), pal):
        a2.barh(y2, I.loc[c].values, left=left, color=col, hatch=hat, edgecolor='black', lw=0.5, height=0.7, label=lb, zorder=2); left += I.loc[c].values
    a2.barh(y2, 1-left, left=left, color='white', edgecolor='black', lw=0.5, height=0.7, label='all other features', zorder=2)
    for yv, s4 in zip(y2, left): a2.text(s4-0.01, yv, f'{100*s4:.0f}%', ha='right', va='center', fontsize=8.5, color='white', fontweight='bold', bbox=dict(fc='black', ec='none', pad=0.6, alpha=0.55))
    a2.set_yticks(y2); a2.set_yticklabels([nm[o] for o in order]); a2.set_xlim(0, 1); a2.set_xlabel('Share of importance (label: four baseline-experience features together)'); a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.4, -0.16), ncol=3, handleheight=1.0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    a1.text(-0.42, 1.03, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.42, 1.03, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(h_pad=2.0)
    # Shows: Fig. 8: (a) leave-one-day-out R2 of eleven predictors for Max-Pressure (0.10 to 0.14); (b) stacked importance shares of eleven explanation outputs, the four baseline-experience features against all others.
    # Methods:
    # 1. Eleven predictors scored by leave-one-day-out R2 with 95% intervals over days (xai_models_mp.csv); the noise ceiling is the cross-seed correlation (xai_pipe_mp.json).
    # 2. Eleven explanation outputs (xai_importances_mp.csv); negative permutation importances clipped at zero, then each column normalised to sum to one.
    # 3. Labels give the summed share of the four baseline-experience features.
    save(fig, 'xai_v2_fig_models_rev')
if 'approach' in which:
    Pb = pd.read_csv('xai_pipe_mp_approach_level.csv').sort_values('pct').reset_index(drop=True); fig, ax = plt.subplots(figsize=(4.4, 3.3))
    cl = [BL if (p < 0 and t < -1.96) else LB if p < 0 else OR if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
    ec = ['black' if abs(t) > 1.96 else 'none' for t in Pb.t]
    ax.bar(Pb.index, Pb.pct, color=cl, edgecolor=ec, linewidth=0.3, width=0.9, zorder=2); ax.axhline(0, color='black', lw=0.7); ax.set_xlabel('Approaches, ordered by effect (n = %d)' % len(Pb)); ax.set_ylabel('Change in CO$_2$ of the approach (%)')
    ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    w = (Pb.pct > 0).mean(); sb = (Pb.t < -1.96).mean(); sw = (Pb.t > 1.96).mean()
    ax.text(0.03, 0.97, f'lower CO$_2$: {100*(1-w):.1f}%\n({100*sb:.1f}% clearly)', transform=ax.transAxes, color=BL, fontsize=9, va='top', fontweight='bold')
    ax.text(0.97, 0.04, f'higher CO$_2$: {100*w:.1f}%\n({100*sw:.1f}% clearly)', transform=ax.transAxes, color=OR, fontsize=9, ha='right', fontweight='bold')
    # Shows: Fig. 6: bars of approach-level CO2 change under Max-Pressure ordered by effect (104 approaches); dark outlined bars have |t| > 1.96.
    # Methods:
    # 1. Approach-level paired CO2 change in % of the approach baseline (xai_pipe_mp_approach_level.csv), seeds pooled.
    # 2. t statistic over seeds and vehicles of the approach; |t| > 1.96 is marked as clearly different from zero.
    save(fig, 'xai_v2_fig_approaches_rev')
if 'rank' in which:
    lift = pd.read_csv('xai_pipe_mp_vehicle_lift.csv'); sh = json.load(open('xai_pipe_mp_shap.json'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw={'width_ratios': [1, 1.05]})
    a1.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=4.5, lw=1.0, label='predicted'); a1.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=4.5, lw=1.3, label='observed')
    a1.axhline(0, color='black', lw=0.7); a1.set_xlabel('Decile of predicted effect\n(1 = largest predicted saving)'); a1.set_ylabel('Mean CO$_2$ change per vehicle (g)')
    a1.legend(frameon=False, fontsize=9); a1.grid(lw=0.3, alpha=0.5); [a1.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    names = {'b_timeloss': 'Baseline time loss', 'b_stop': 'Baseline stop prob.', 'veh_per_h': 'Demand (veh/h)', 'arm_share': 'Approach share', 'b_stopped_s': 'Baseline stopped time', 'b_speed': 'Baseline speed', 'cycle_s': 'Cycle length', 'arm_in': 'Approach index'}
    r = pd.Series(sh['rank']).head(8)[::-1]; top = [k for k in r.index if k in ('b_timeloss', 'b_stop', 'b_stopped_s')]
    a2.barh([names.get(k, k) for k in r.index], r.values, color=[BL if k in top else 'white' for k in r.index], edgecolor='black', lw=0.5, hatch=None, zorder=2); a2.set_xlabel('Mean |SHAP|\n(g CO$_2$ per vehicle)')
    a2.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    a1.text(-0.22, 1.04, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.62, 1.04, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10); fig.tight_layout()
    # Shows: Fig. 7: (a) predicted and observed mean CO2 change by decile of predicted effect (LightGBM, leave-one-day-out); (b) mean |SHAP| of the eight leading features.
    # Methods:
    # 1. Out-of-fold predictions grouped in deciles (xai_pipe_mp_vehicle_lift.csv).
    # 2. Mean absolute TreeSHAP values (xai_pipe_mp_shap.json); filled bars = baseline-experience features.
    save(fig, 'xai_v2_fig_ranking_shap_rev')
print('ok')
