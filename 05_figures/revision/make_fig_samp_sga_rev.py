"""Fig. 10 (revision): SAMP against Max-Pressure and Advanced-MP (decomposition) and the SGA heads.
Revision for Scientific Reports: drawn at the printed width (6.6 in), fonts 8.5-10 pt, hatches and line styles that survive grayscale printing."""
import numpy as np, pandas as pd, matplotlib, warnings, sys, os
matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
sys.path.insert(0, '/mnt/project-files/thesis/paper4_xai'); import xai_sga_core as K
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'hatch.linewidth': 0.8})
BL, OR, GR, TE, LB = '#0072B2', '#D55E00', '#555555', '#009E73', '#56B4E9'
T = pd.read_csv('xai_samp_controllers.csv').set_index('controller')
fig = plt.figure(figsize=(6.6, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.32)
a = fig.add_subplot(gs[0, :]); cats = [('stoppers_pct', 'vehicles that stop'), ('non_pct', 'vehicles that do not stop'), ('net_pct', 'net')]
sty = [('Max-Pressure', BL, '', 'white'), ('Advanced-MP', 'white', '////', BL), ('SAMP', TE, '..', 'black')]
for j, (c, fc, hat, hc) in enumerate(sty):
    for i, (k, lab) in enumerate(cats):
        v = T.loc[c, k]; lo, hi = T.loc[c, k+'_lo'], T.loc[c, k+'_hi']; x = i + (j-1)*0.25
        a.bar(x, v, 0.23, color=fc, edgecolor=hc if hat else 'black', hatch=hat, lw=0.7, label=c if i == 0 else None, zorder=2)
        a.errorbar(x, v, yerr=[[v-lo], [hi-v]], color='k', lw=0.8, capsize=2.2, zorder=3)
        a.text(x, (hi if v > 0 else lo) + (0.7 if v > 0 else -0.7), f'{v:+.1f}'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top', fontsize=8.5)
a.axhline(0, c='k', lw=0.7); a.set_xticks(range(3)); a.set_xticklabels([l for _, l in cats], fontsize=9.5); a.set_ylabel('Change in CO$_2$\n(% of baseline total)')
a.set_ylim(-16, 18); a.legend(frameon=False, fontsize=9, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handlelength=1.8, handleheight=1.0)
[a.spines[s].set_visible(False) for s in ('top', 'right')]; a.grid(axis='y', lw=0.3, alpha=0.5, zorder=0)
H = {c: K.fit_heads(c) for c in ['Max-Pressure', 'SAMP']}
for pi, (head, ttl) in enumerate([(False, 'SGA head: vehicles that do not stop'), (True, 'SGA head: vehicles that stop')]):
    b = fig.add_subplot(gs[1, pi])
    for c, col, ls in [('Max-Pressure', BL, '-'), ('SAMP', TE, '--')]:
        m = H[c][head]; i = K.feat.index('b_timeloss'); d = m.explain_global().data(i)
        e = np.asarray(d['names'], float); s = np.asarray(d['scores'], float) + m.intercept_
        xs = np.repeat(e, 2)[1:-1]; ys = np.repeat(s, 2)
        b.plot(xs, ys, color=col, lw=1.5, ls=ls, label=c); b.axhline(m.intercept_, color=col, lw=0.9, ls=':')
    b.axhline(0, c='k', lw=0.6); b.set_xscale('symlog', linthresh=1); b.set_xlim(0, 120 if head else 30)
    b.set_xlabel('Baseline time loss (s)'); b.set_ylabel('Intercept + time-loss term (g)'); b.set_title(ttl, fontsize=9.5)
    [b.spines[s].set_visible(False) for s in ('top', 'right')]; b.grid(lw=0.3, alpha=0.5)
    if pi == 0: b.legend(frameon=False, fontsize=9, loc='upper right', handlelength=2.4)
    b.text(-0.24, 1.06, '(b)' if pi == 0 else '(c)', transform=b.transAxes, fontweight='bold', fontsize=10)
a.text(-0.1, 1.08, '(a)', transform=a.transAxes, fontweight='bold', fontsize=10)
# Shows: Fig. 10: (a) grouped bars of CO2 change by baseline status for Max-Pressure, Advanced-MP and SAMP; SAMP lowers the non-stopper cost (+5.7 vs +7.1) and the net (-3.6 vs -2.2). (b,c) SGA head shape functions of baseline time loss.
# Methods:
# 1. Bars: paired vehicle-level CO2 change (controller minus actuated) by baseline status, in % of total baseline CO2, from xai_samp_controllers.csv (39 held-out recordings, seeds 0-2).
# 2. Error bars: 95% intervals from the day-level bootstrap (16 recording days).
# 3. Panels b and c: status-gated additive model refitted with the stored settings (xai_sga_core.fit_heads); curve = head intercept + shape function of baseline time loss; dotted lines = head intercepts.
# 4. Horizontal axis of b and c is symmetric-log (linear below 1 s).
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/xai_fig_samp_sga_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print({c: (round(H[c][False].intercept_, 2), round(H[c][True].intercept_, 2)) for c in H})
