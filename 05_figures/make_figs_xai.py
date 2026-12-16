import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, RD, TE = '#0072B2', '#D55E00', '#555555', '#CC3311', '#009E73'
# ---------- Fig 1 design
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.axis('off'); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6)
def box(x, y, w, h, t, fc, ec, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.08', fc=fc, ec=ec, lw=0.9))
    ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=fs, linespacing=1.3)
def arr(a, b, c=GR): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=0.9, color=c))
box(0.05, 1.65, 1.9, 1.3, '39 held-out\nrecordings\nsame demand,\nsame departures', '#EEF3F8', BL)
box(2.6, 3.0, 2.3, 1.0, 'Actuated control\n3 evaluation seeds', '#F5F5F5', GR)
box(2.6, 0.6, 2.3, 1.3, 'Digital-twin controller\nT1 to T4 x 3 seeds\n(12 cells)', '#FDF1E7', OR)
arr((2.0, 2.6), (2.55, 3.3)); arr((2.0, 2.0), (2.55, 1.3))
box(5.6, 1.55, 2.2, 1.5, 'Pair vehicles by id\n\u0394 = controller \u2212 actuated\nCO$_2$, delay, stopped time', '#EAF6F1', TE, fs=7.9)
arr((4.95, 3.4), (5.55, 2.8)); arr((4.95, 1.3), (5.55, 1.85))
box(5.6, 3.5, 2.2, 0.8, 'Baseline status of each\nvehicle from the other\ntwo seeds', '#FFFFFF', GR, fs=7.2)
arr((6.7, 3.45), (6.7, 3.1), GR)
box(8.6, 3.2, 2.35, 1.2, '1  Who gains, who pays\n(stoppers vs non-stoppers,\nplacebo check)', '#FFFFFF', BL, fs=7.8)
box(8.6, 1.7, 2.35, 1.2, '2  Approach-level transfer\n(106 approaches)', '#FFFFFF', BL, fs=7.8)
box(8.6, 0.2, 2.35, 1.2, '3  Who can be told\nin advance (gradient\nboosting, SHAP)', '#FFFFFF', BL, fs=7.6)
for y in (3.8, 2.3, 0.8): arr((7.85, 2.3), (8.55, y), BL)
fig.savefig('figures/xai_fig1_design.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig1_design.pdf', bbox_inches='tight')
# ---------- Fig 2 decomposition
d = pd.read_csv('xai_decomposition.csv', index_col=0)
fig, ax = plt.subplots(figsize=(3.6, 2.9))
lab = ['Baseline\nstoppers\n(59% of vehicles)', 'Baseline\nnon-stoppers\n(41%)', 'Net']
keys = ['stoppers_pct_total', 'non_pct_total', 'net_pct']; cols = [BL, OR, GR]
v = [d.loc[k, 'estimate'] for k in keys]; lo = [d.loc[k, 'ci_low'] for k in keys]; hi = [d.loc[k, 'ci_high'] for k in keys]
ax.bar(range(3), v, color=cols, width=0.55, zorder=2)
ax.errorbar(range(3), v, yerr=[np.array(v)-np.array(lo), np.array(hi)-np.array(v)], fmt='none', ecolor='black', capsize=3, lw=0.8, zorder=3)
for i, x in enumerate(v): ax.text(i+0.33, x/2, f'{x:+.1f}%'.replace('-', '\u2212'), ha='left', va='center', fontsize=9, fontweight='bold')
ax.axhline(0, color='black', lw=0.6)
ax.set_xlim(-0.5, 2.9); ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel('Change in CO$_2$ (% of total baseline CO$_2$)'); ax.set_ylim(-14, 10)
ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
ax.text(2.85, -13.2, 'Placebo (actuated vs actuated, same rule):\nall three within ±1.0% of total CO$_2$', fontsize=7, ha='right', color=GR, style='italic')
fig.savefig('figures/xai_fig2_decomposition.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig2_decomposition.pdf', bbox_inches='tight')
# ---------- Fig 3 approach level
Pb = pd.read_csv('xai_approach_level.csv').sort_values('pct').reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.6, 2.9))
cl = ['#0072B2' if (p < 0 and t < -1.96) else '#9DB7CC' if p < 0 else '#D55E00' if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
ax.bar(Pb.index, Pb.pct, color=cl, width=0.9, zorder=2)
ax.axhline(0, color='black', lw=0.6); ax.set_xlabel('Approaches, ordered by effect (n = %d)' % len(Pb)); ax.set_ylabel('Change in CO$_2$ of the approach (%)')
ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
w = (Pb.pct > 0).mean(); sb = (Pb.t < -1.96).mean(); sw = (Pb.t > 1.96).mean()
ax.text(0.04, 0.96, f'lower CO$_2$: {100*(1-w):.0f}% ({100*sb:.0f}% clearly)', transform=ax.transAxes, color=BL, fontsize=8, va='top', fontweight='bold')
ax.text(0.96, 0.05, f'higher CO$_2$: {100*w:.0f}% ({100*sw:.0f}% clearly)', transform=ax.transAxes, color=OR, fontsize=8, ha='right', fontweight='bold')
fig.savefig('figures/xai_fig3_approaches.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig3_approaches.pdf', bbox_inches='tight')
# ---------- Fig 4 ranking + shap
lift = pd.read_csv('xai_vehicle_lift.csv'); lift['dec'] = lift['dec'] if 'dec' in lift else range(10); sh = json.load(open('xai_vehicle_shap.json'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.05]})
a1.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=4, lw=0.9, label='predicted'); a1.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=4, lw=1.1, label='observed')
a1.axhline(0, color='black', lw=0.6); a1.set_xlabel('Decile of predicted effect (1 = largest predicted saving)'); a1.set_ylabel('Mean CO$_2$ change per vehicle (g)')
a1.legend(frameon=False, fontsize=8); a1.grid(lw=0.3, alpha=0.5); [a1.spines[s].set_visible(False) for s in ('top', 'right')]
names = {'b_timeloss': 'Baseline time loss', 'b_stop': 'Baseline stop probability', 'veh_per_h': 'Recording demand (veh/h)', 'depart_frac': 'Departure time in recording', 'arm_share': 'Approach share of demand',
         'b_stopped_s': 'Baseline stopped time', 'b_speed': 'Baseline speed', 'cycle_s': 'Cycle length'}
r = pd.Series(sh['rank']).head(8)[::-1]
a2.barh([names.get(k, k) for k in r.index], r.values, color=[BL if k in ('b_timeloss', 'b_stop') else '#9DB7CC' for k in r.index], zorder=2)
a2.set_xlabel('Mean |SHAP| (g CO$_2$ per vehicle)'); a2.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
a1.text(-0.18, 1.04, '(a)', transform=a1.transAxes, fontweight='bold'); a2.text(-0.62, 1.04, '(b)', transform=a2.transAxes, fontweight='bold')
fig.tight_layout(); fig.savefig('figures/xai_fig4_ranking_shap.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig4_ranking_shap.pdf', bbox_inches='tight')
print('ok')
