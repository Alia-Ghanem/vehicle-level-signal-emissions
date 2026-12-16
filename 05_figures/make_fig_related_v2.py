"""Related-work positioning map (Fig. 1 of the independent version)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, TE = '#0072B2', '#D55E00', '#666666', '#009E73'
fig = plt.figure(figsize=(7.2, 3.5))
ax = fig.add_axes([0.205, 0.17, 0.485, 0.70]); ax.set_xlim(-0.55, 2.55); ax.set_ylim(-0.8, 2.8)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['a mean or\ntotal', 'a spread over\ngroups', 'a counterfactual\nper vehicle'], fontsize=7)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(['nothing', 'the controller\'s\ndecision', 'a model of\nthe effect'], fontsize=7)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.tick_params(length=2, width=0.5)
ax.set_xlabel('What is measured about the emission effect', fontsize=7.8, fontweight='bold', labelpad=4)
ax.set_ylabel('What is explained', fontsize=7.8, fontweight='bold', labelpad=4)
ax.add_patch(FancyBboxPatch((1.5, 1.6), 1.0, 0.95, boxstyle='round,pad=0,rounding_size=0.08', fc='#EAF3FA', ec=BL, lw=1.0, ls='--'))
def bub(x, y, lab, ref, c=GR, a=0.9, s=260, dx=0, dy=-0.17):
    ax.scatter([x], [y], s=s, c=c, alpha=a, edgecolors='white', linewidths=1, zorder=3)
    ax.text(x+dx, y+dy, lab, ha='center', va='top', fontsize=6.4, fontweight='bold', linespacing=1.0, zorder=4)
    ax.text(x+dx, y+dy-0.125*(lab.count('\n')+1)-0.04, ref, ha='center', va='top', fontsize=5.6, style='italic', color='#444444', linespacing=1.0, zorder=4)
bub(0, 0, 'Emission-oriented\ncontrol and assessment', 'Wei 21; Kovari 21;\nAgand 23; Wu 25')
bub(1, 0, 'Equitable delay\ncontrol', 'Liang 20 (delay only)', a=0.55)
bub(0, 1, 'Interpretable RL,\nprogrammatic policies', 'Rizzo 19; Glanois 24; Gu 24')
bub(2, 1, 'Causal ML,\nheterogeneous effects', 'Athey 16; Kunzel 19\n(estimated, not observed)', a=0.55)
bub(0, 2, 'Attribution and\nvalidation methods', 'Lundberg 17, 20; Roberts 17')
ax.scatter([2], [2.0], s=700, c=BL, marker='*', edgecolors='white', linewidths=0.8, zorder=5)
ax.text(2, 1.86, 'This paper', ha='center', va='top', fontsize=7, fontweight='bold', color=BL, zorder=6)
ax.text(2, 2.5, 'no cited work here', ha='center', va='top', fontsize=5.8, style='italic', color=BL)
ax.set_title('Positioning among the cited strands', fontsize=8.2, fontweight='bold', loc='left', pad=6)
# right panel: what the mean hides
bx = fig.add_axes([0.775, 0.30, 0.21, 0.52])
vals = [-2.2, -9.3, 7.1]; cols = [GR, OR, BL]
bx.bar([0, 1.3, 2.3], vals, width=0.8, color=cols)
bx.axhline(0, color='black', lw=0.6)
for x, v in zip([0, 1.3, 2.3], vals): bx.text(x, v+(0.8 if v > 0 else -0.8), f'{v:+.1f}%'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top', fontsize=7, fontweight='bold')
bx.set_xticks([0, 1.3, 2.3]); bx.set_xticklabels(['what a\nmean\nreports', 'vehicles\nthat stop', 'vehicles\nthat do not'], fontsize=6.2)
bx.set_ylim(-14, 11); bx.set_yticks([-10, -5, 0, 5, 10]); bx.tick_params(length=2, width=0.5, labelsize=6.2)
bx.set_ylabel('change in CO$_2$ (% of baseline total)', fontsize=6.4)
for s in ('top', 'right'): bx.spines[s].set_visible(False)
bx.set_title('What the mean hides\n(Max-Pressure, paper results)', fontsize=7.6, fontweight='bold', loc='left', pad=6)
fig.savefig('figures/xai_fig_related_v2.png', dpi=300, bbox_inches='tight', pad_inches=0.04); fig.savefig('figures/xai_fig_related_v2.pdf', bbox_inches='tight', pad_inches=0.04)
