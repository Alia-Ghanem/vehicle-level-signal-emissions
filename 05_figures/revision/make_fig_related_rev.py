"""Fig. 1 (revision): positioning map of the cited strands, redrawn at the printed width (6.6 in) with 8.5-10 pt text.
Adds the strands named in the review (fairness- and person-based signal control; pressure-based learned control).
Positions follow the stated aims of the cited works; this is not a systematic review."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'hatch.linewidth': 0.7})
BL, OR, GR, TE = '#0072B2', '#D55E00', '#666666', '#009E73'
fig = plt.figure(figsize=(6.6, 4.6))
ax = fig.add_axes([0.165, 0.16, 0.56, 0.74]); ax.set_xlim(-0.6, 2.6); ax.set_ylim(-1.25, 2.75)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['a mean or\ntotal', 'a spread over\ngroups', 'a counterfactual\nper vehicle'], fontsize=8.5)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(['nothing', "the controller's\ndecision", 'a model of\nthe effect'], fontsize=8.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.tick_params(length=2, width=0.5)
ax.set_xlabel('What is measured about the effect of a controller', fontsize=9.5, fontweight='bold', labelpad=4)
ax.set_ylabel('What is explained', fontsize=9.5, fontweight='bold', labelpad=4)
ax.add_patch(FancyBboxPatch((1.5, 1.55), 1.05, 1.0, boxstyle='round,pad=0,rounding_size=0.08', fc='#EAF3FA', ec=BL, lw=1.0, ls='--'))
def bub(x, y, lab, ref, a=0.9, s=230, dy=-0.15):
    ax.scatter([x], [y], s=s, c=GR, alpha=a, edgecolors='white', linewidths=1, zorder=3)
    ax.text(x, y+dy, lab, ha='center', va='top', fontsize=8.5, fontweight='bold', linespacing=0.95, zorder=4)
    ax.text(x, y+dy-0.15*(lab.count('\n')+1)-0.03, ref, ha='center', va='top', fontsize=8.5, style='italic', color='#333333', linespacing=0.95, zorder=4)
bub(0, 0, 'Emission and\npressure-based\ncontrol', 'Varaiya 13; Wei 19;\nChen 20; Kovari 21;\nAgand 23; Wu 25')
bub(1.05, 0, 'Fairness- and\nperson-based\ncontrol', 'Christofa 13;\nLiang 20; Zhang 23;\nZhang 24; Cederle 25', a=0.55)
bub(0, 1, 'Interpretable RL,\nprogrammatic policies', 'Rizzo 19; Glanois 24; Gu 24')
bub(2, 1, 'Causal ML,\nheterogeneous effects', 'Athey 16; Kunzel 19\n(estimated, not observed)', a=0.55)
bub(0, 2, 'Attribution and\nglass-box models', 'Lundberg 17, 20; Lou 13')
ax.scatter([2], [2.0], s=650, c=BL, marker='*', edgecolors='white', linewidths=0.8, zorder=5)
ax.text(2, 1.84, 'This paper', ha='center', va='top', fontsize=9.5, fontweight='bold', color=BL, zorder=6)
ax.text(2, 2.47, 'no reviewed work here', ha='center', va='top', fontsize=8.5, style='italic', color=BL)
ax.set_title('(a) Positioning among the cited strands', fontsize=9.5, fontweight='bold', loc='left', pad=6, x=-0.25)
bx = fig.add_axes([0.815, 0.30, 0.185, 0.56])
vals = [-2.2, -9.3, 7.1]; xs = [0, 1.15, 2.15]
for x, v, fc, hat, ec in zip(xs, vals, [GR, BL, 'white'], ['..', '', '////'], ['black', 'black', OR]): bx.bar(x, v, width=0.8, color=fc, hatch=hat, edgecolor=ec, lw=0.7)
bx.axhline(0, color='black', lw=0.6)
for x, v in zip(xs, vals): bx.text(x, v+(0.7 if v > 0 else -0.7), f'{v:+.1f}%'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top', fontsize=8.5, fontweight='bold')
bx.set_xticks(xs); bx.set_xticklabels(['mean', 'stop-\npers', 'non-\nstop-\npers'], fontsize=8.5)
bx.set_ylim(-14, 11); bx.set_yticks([-10, -5, 0, 5, 10]); bx.tick_params(length=2, width=0.5, labelsize=8.5)
bx.set_ylabel('CO$_2$ change (% of baseline total)', fontsize=8.5)
for s in ('top', 'right'): bx.spines[s].set_visible(False)
bx.set_title('(b) What the mean hides\n(Max-Pressure)', fontsize=9.5, fontweight='bold', loc='left', pad=6, x=-0.5)
# Shows: Fig. 1: (a) map of cited strands by what they measure (mean, spread, per-vehicle counterfactual) and what they explain; this paper sits at per-vehicle counterfactual with a model of the effect. (b) Max-Pressure: -2.2% mean as -9.3% for stoppers and +7.1% for non-stoppers.
# Methods:
# 1. Panel (a) is a qualitative map: positions follow the stated aims of the cited works, not a systematic review.
# 2. Panel (b) uses the Max-Pressure decomposition reported in Table 3 (39 held-out recordings, seeds 0-2).
fig.savefig('figures/xai_fig_related_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print('ok')
