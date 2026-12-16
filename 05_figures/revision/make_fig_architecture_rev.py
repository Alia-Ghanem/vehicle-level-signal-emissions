"""Fig. 2 (revision): architecture of the explanation framework with mini-graphics. Same stages as make_fig_architecture_v3.py,
re-laid out at the printed width (6.6 in) in two rows so that all text is 8.5-10 pt. Wording follows the revision
('calibrated SUMO model' instead of 'twin', 'gains and costs by status' instead of 'who gains, who pays'); Advanced-MP is shown
among the controllers because the paper compares SAMP with it. Mini-graphics are icons, not results."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9, 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'hatch.linewidth': 0.7})
BL, OR, GR, TE, LG, SK = '#0072B2', '#D55E00', '#555555', '#009E73', '#F1F4F8', '#56B4E9'
W, H = 6.6, 6.55
fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); Y1 = H/W*100; bg.set_xlim(0, 100); bg.set_ylim(0, Y1); bg.axis('off')
def box(x, y, w, h, fc=LG, ec='#9AA7B4', lw=0.8, r=1.0, ls='-'): bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls))
def inset(x, y, w, h): return fig.add_axes([x/100, y/Y1, w/100, h/Y1])
def arrow(x0, y0, x1, y1, c=GR): bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=10, lw=1.2, color=c, shrinkA=0, shrinkB=0))
def head(x, w, y, n, s): bg.text(x+w/2, y, f'{n}  {s}', ha='center', va='center', fontsize=10, fontweight='bold')
rng = np.random.default_rng(3)
R1y, R1h, R2y, R2h = 61.0, 36.0, 17.5, 35.0
P1, P2, P3 = (0.5, 31.0), (34.5, 31.0), (68.5, 31.0); P4, P5 = (34.5, 65.0), (0.5, 31.0)
for (x, w), n, s in [(P1, 1, 'Data'), (P2, 2, 'Runs'), (P3, 3, 'Pairing')]: box(x, R1y, w, R1h); head(x, w, R1y+R1h-3.2, n, s)
for (x, w), n, s in [(P4, 4, 'Analyses'), (P5, 5, 'Outputs')]: box(x, R2y, w, R2h); head(x, w, R2y+R2h-3.2, n, s)
arrow(31.6, R1y+R1h/2, 34.4, R1y+R1h/2); arrow(65.6, R1y+R1h/2, 68.4, R1y+R1h/2); arrow(94.0, R1y-0.1, 94.0, R2y+R2h+0.1); arrow(34.4, R2y+R2h/2, 31.6, R2y+R2h/2)
# 1 data: intersection with vehicles
a = inset(2.0, 72.0, 15.5, 17.5); a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.axis('off'); a.set_aspect('equal')
a.add_patch(Rectangle((-1, -0.17), 2, 0.34, fc='#B9C2CC', ec='none')); a.add_patch(Rectangle((-0.17, -1), 0.34, 2, fc='#B9C2CC', ec='none'))
for xy in ([[-1, -0.17], [0, 0]], [[0.17, 1], [0, 0]]): a.plot(*xy, ls=(0, (3, 3)), c='white', lw=0.6)
for xy in ([[0, 0], [-1, -0.17]], [[0, 0], [0.17, 1]]): a.plot(*xy, ls=(0, (3, 3)), c='white', lw=0.6)
for (x, y, c) in [(-0.75, 0.05, OR), (-0.55, 0.05, BL), (-0.35, 0.05, BL), (0.7, -0.06, BL), (0.45, -0.06, OR), (0.05, 0.7, BL), (0.05, 0.45, OR), (-0.06, -0.7, BL), (-0.06, -0.45, BL), (-0.06, -0.9, OR)]:
    hz = abs(y) < 0.2
    a.add_patch(Rectangle((x-0.07, y-0.045) if hz else (x-0.045, y-0.07), 0.14 if hz else 0.09, 0.09 if hz else 0.14, fc=c, ec='none'))
a.add_patch(Rectangle((-0.99, -0.99), 1.98, 1.98, fc='none', ec=GR, lw=0.7, ls=(0, (2, 2))))
bg.text(18.6, 80.5, 'SinD drone\ntrajectories;\n39 held-out\nrecordings', ha='left', va='center', fontsize=8.5, linespacing=1.05)
box(3.0, 63.0, 26.0, 5.6, fc='white'); bg.text(16.0, 65.8, 'calibrated SUMO model', ha='center', va='center', fontsize=9)
# 2 runs: phase timelines
cx, cw = P2
tl = [('Actuated (baseline)', GR, [5, 3, 4, 3, 6, 2, 4, 3]), ('Max-Pressure', BL, [3]*10), ('Advanced-MP', SK, [3, 4, 3, 3, 4, 3, 3, 4]),
      ('PPO (3 agents)', OR, [2, 4, 3, 2, 5, 3, 2, 4, 3]), ('SAMP (proposed)', TE, [4, 2, 5, 3, 3, 2, 5, 3])]
for k, (nm, c, segs) in enumerate(tl):
    y = 86.5 - k*4.6
    bg.text(cx+1.2, y+1.2, nm, ha='left', va='center', fontsize=8.5, fontweight='bold' if 'SAMP' in nm else 'normal')
    tot = sum(segs); x = cx+17.0; span = cw-18.2
    for j, s in enumerate(segs):
        ww = s/tot*span; bg.add_patch(Rectangle((x, y), ww-0.25, 2.4, fc=c if j % 2 == 0 else 'white', ec=c, lw=0.6)); x += ww
bg.text(cx+cw/2, 64.6, 'signal phases over time;\nsame demand and seeds', ha='center', va='center', fontsize=8.5, style='italic', linespacing=1.0)
# 3 pairing: dumbbells (icon)
cx, cw = P3
a = inset(cx+2.0, 73.0, cw-4.0, 15.0); a.patch.set_alpha(0)
vals = [(8.0, 6.2, 's'), (7.1, 4.6, 's'), (9.0, 6.0, 's'), (6.0, 3.7, 's'), (7.6, 5.4, 's'), (3.1, 4.4, 'n'), (2.4, 3.9, 'n'), (3.5, 5.2, 'n'), (2.8, 4.5, 'n')]
for i, (b, c, k) in enumerate(vals):
    col, mk = (BL, 'v') if k == 's' else (OR, '^')
    a.plot([b, c], [i, i], c=col, lw=1.0, alpha=0.8); a.scatter([b], [i], s=12, c=GR, zorder=3); a.scatter([c], [i], s=16, c=col, marker=mk, zorder=3)
a.text(1.6, 2.0, 'stoppers', ha='left', va='center', fontsize=8.5, color=BL, fontweight='bold')
a.text(9.9, 6.5, 'non-\nstoppers', ha='right', va='center', fontsize=8.5, color='#A84300', fontweight='bold', linespacing=0.95)
a.set_ylim(-0.8, len(vals)-0.2); a.set_xlim(1.5, 10); a.set_yticks([]); a.set_xticks([]); [a.spines[s].set_visible(False) for s in ('top', 'right', 'left')]
a.set_xlabel('CO$_2$ of one vehicle', fontsize=8.5, labelpad=1)
bg.scatter([cx+3.4], [69.3], s=14, c=GR); bg.text(cx+4.6, 69.3, 'actuated', ha='left', va='center', fontsize=8.5)
bg.scatter([cx+16.2], [69.3], s=16, c=BL, marker='v'); bg.scatter([cx+17.6], [69.3], s=16, c=OR, marker='^'); bg.text(cx+18.8, 69.3, 'controller', ha='left', va='center', fontsize=8.5)
box(cx+1.5, 62.6, cw-3.0, 5.0, fc='white'); bg.text(cx+cw/2, 65.1, 'each vehicle against itself;\nstatus from other seeds', ha='center', va='center', fontsize=8.5, linespacing=1.0)
# 4 analyses: four mini plots (icons)
cx, cw = P4
def mini(px, py, pw, ph):
    m = inset(px, py, pw, ph); [m.spines[s].set_visible(False) for s in ('top', 'right')]; m.set_xticks([]); m.set_yticks([]); return m
def badge(px, py, L): bg.add_patch(Rectangle((px, py), 2.8, 2.8, fc=TE, ec='none')); bg.text(px+1.4, py+1.4, L, ha='center', va='center', fontsize=9, color='white', fontweight='bold')
gx = [cx+4.0 + j*15.6 for j in range(4)]; gy, gw, gh = 28.5, 11.0, 13.5
m = mini(gx[0], gy, gw, gh); m.bar([0], [-9.3], color=BL, width=0.7); m.bar([1], [7.1], color='white', hatch='////', edgecolor=OR, lw=0.7, width=0.7); m.axhline(0, c='k', lw=0.5); m.spines['bottom'].set_visible(False)
m = mini(gx[1], gy, gw, gh); v = np.sort(np.r_[rng.normal(-9, 6, 66), rng.normal(6, 5, 38)]); m.bar(range(len(v)), v, color=[BL if x < 0 else OR for x in v], width=1.0); m.axhline(0, c='k', lw=0.5); m.spines['bottom'].set_visible(False)
m = mini(gx[2], gy, gw, gh); xs = np.linspace(0, 1, 10); m.plot(xs, -9+xs*18+rng.normal(0, 0.8, 10), c=TE, lw=1.1, marker='o', ms=2.2); m.plot([0, 1], [-9, 9], c='#999999', lw=0.6, ls='--')
m = mini(gx[3], gy, gw, gh); imp = [1.0, 0.8, 0.35, 0.2, 0.12]; m.barh(range(5)[::-1], imp, color=[TE, TE, '#C9D1D9', '#C9D1D9', '#C9D1D9'], edgecolor='#555555', lw=0.4, height=0.7); m.spines['left'].set_color('#999999')
for j, (L, s) in enumerate(zip('ABCD', ['gains and costs\nby status', 'approaches', '11 predictors\nand SGA', 'explanations'])):
    badge(gx[j]-2.6, gy+gh+0.6, L); bg.text(gx[j]+gw/2, gy-3.6, s, ha='center', va='center', fontsize=8.5, fontweight='bold', linespacing=1.0)
# 5 outputs
cx, cw = P5
for i, s in enumerate(['gains and costs\nby status', 'controller\ncomparison', 'readable\nrule', 'new controller\n(SAMP)']):
    bx = cx + 1.6 + (i % 2)*14.4; by = R2y + 15.5 - (i//2)*13.6
    box(bx, by, 13.4, 11.0, fc='white', ec=TE, lw=1.0); bg.text(bx+6.7, by+5.5, s, ha='center', va='center', fontsize=8.5, linespacing=1.05, fontweight='bold' if 'SAMP' in s else 'normal')
# explanation-guided design loop: outputs back to runs
bg.add_patch(FancyArrowPatch((16.0, R2y+R2h+0.2), (46.0, R1y-0.2), connectionstyle='arc3,rad=-0.25', arrowstyle='-|>', mutation_scale=10, lw=1.2, color=TE, ls=(0, (4, 2))))
bg.text(50.0, (R2y+R2h+R1y)/2, 'explanation-guided design:\nthe finding sets the objective of SAMP', ha='left', va='center', fontsize=8.5, style='italic', color='#00664A', linespacing=1.0)
# safeguards
box(0.5, 0.8, 99.0, 14.4, fc='#FFF6E8', ec='#E0B070'); bg.text(3.0, 12.2, 'Safeguards against artefacts', ha='left', va='center', fontsize=9.5, fontweight='bold')
bg.text(97.5, 12.2, 'simulation only, no field claim', ha='right', va='center', fontsize=8.5, style='italic', color='#333333')
chips = ['independent baseline seeds', 'placebo (actuated vs actuated)', 'day-level bootstrap', 'time-stamped protocols', 'leakage audit L1–L6', 'reruns: 10 seeds, demand, noise']
for i, s in enumerate(chips):
    x = 3.0 + (i % 3)*31.6; y = 6.3 if i < 3 else 1.9
    box(x, y, 30.0, 3.6, fc='white', ec='#E0B070', lw=0.7, r=1.6); bg.text(x+15.0, y+1.8, s, ha='center', va='center', fontsize=8.5)
# Shows: Fig. 2: architecture: data, controller runs, pairing of each vehicle with itself, four analyses and outputs, with the safeguards strip; a dashed arrow marks the explanation-guided design of SAMP.
# Methods:
# 1. Diagram, not a result: the mini-graphics are icons with illustrative values (bars of panel 4A echo the Max-Pressure decomposition, -9.3 and +7.1).
# 2. Stages and safeguards as described in the Methods section; the rerun chip refers to the post hoc robustness reruns of the revision.
fig.savefig('figures/xai_fig_architecture_rev.png', dpi=600, pad_inches=0.04); plt.close(fig)
print('ok')
