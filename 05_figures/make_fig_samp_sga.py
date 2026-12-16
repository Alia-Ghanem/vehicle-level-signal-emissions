"""Fig. 9: SAMP against Max-Pressure (decomposition) and the status-gated additive model (SGA) heads for both controllers."""
import numpy as np, pandas as pd, matplotlib, warnings
matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, '/mnt/project-files/thesis/paper4_xai'); import xai_sga_core as K
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, TE = '#0072B2', '#D55E00', '#555555', '#009E73'
T = pd.read_csv('xai_samp_controllers.csv').set_index('controller')
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={'width_ratios': [1.15, 1, 1]})
a = ax[0]; cats = [('stoppers_pct', 'vehicles\nthat stop'), ('non_pct', 'vehicles that\ndo not stop'), ('net_pct', 'net')]
for j, (c, col) in enumerate([('Max-Pressure', BL), ('Advanced-MP', '#56B4E9'), ('SAMP', TE)]):
    for i, (k, lab) in enumerate(cats):
        v = T.loc[c, k]; lo, hi = T.loc[c, k+'_lo'], T.loc[c, k+'_hi']; x = i + (j-1)*0.27
        a.bar(x, v, 0.25, color=col, label=c if i == 0 else None, zorder=2); a.errorbar(x, v, yerr=[[v-lo], [hi-v]], color='k', lw=0.6, capsize=1.5, zorder=3)
        a.text(x, (hi if v > 0 else lo) + (0.6 if v > 0 else -0.6), f'{v:+.1f}'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top', fontsize=5.4)
a.axhline(0, c='k', lw=0.6); a.set_xticks(range(3)); a.set_xticklabels([l for _, l in cats], fontsize=6.6); a.set_ylabel('Change in CO$_2$ (% of baseline total)')
a.set_ylim(-15, 18); a.legend(frameon=False, fontsize=5.9, loc='upper center', ncol=3, columnspacing=0.7, handlelength=1.0, handletextpad=0.4); [a.spines[s].set_visible(False) for s in ('top', 'right')]; a.grid(axis='y', lw=0.3, alpha=0.5, zorder=0)
H = {c: K.fit_heads(c) for c in ['Max-Pressure', 'SAMP']}
for pi, (head, ttl) in enumerate([(False, 'SGA head of vehicles that do not stop'), (True, 'SGA head of vehicles that stop')]):
    b = ax[pi+1]
    for c, col in [('Max-Pressure', BL), ('SAMP', TE)]:
        m = H[c][head]; i = K.feat.index('b_timeloss'); d = m.explain_global().data(i)
        e = np.asarray(d['names'], float); s = np.asarray(d['scores'], float) + m.intercept_
        xs = np.repeat(e, 2)[1:-1]; ys = np.repeat(s, 2)
        b.plot(xs, ys, color=col, lw=1.2, label=c); b.axhline(m.intercept_, color=col, lw=0.6, ls='--')
    b.axhline(0, c='k', lw=0.5); b.set_xscale('symlog', linthresh=1); b.set_xlim(0, 120 if head else 30)
    b.set_xlabel('Baseline time loss (s)'); b.set_ylabel('Head intercept + time-loss term (g)', fontsize=6.8); b.set_title(ttl, fontsize=7.2); [b.spines[s].set_visible(False) for s in ('top', 'right')]; b.grid(lw=0.3, alpha=0.5)
ax[1].legend(frameon=False, fontsize=6.4, loc='upper right')
for k, L in enumerate('abc'): ax[k].text(-0.2 if k else -0.22, 1.05, f'({L})', transform=ax[k].transAxes, fontweight='bold')
fig.tight_layout(w_pad=1.2); fig.savefig('figures/xai_fig_samp_sga.png', dpi=300, bbox_inches='tight', pad_inches=0.04); fig.savefig('figures/xai_fig_samp_sga.pdf', bbox_inches='tight', pad_inches=0.04)
print({c: (round(H[c][False].intercept_, 2), round(H[c][True].intercept_, 2)) for c in H})
