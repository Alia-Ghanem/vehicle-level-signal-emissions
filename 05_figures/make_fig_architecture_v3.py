"""Architecture of the explanation framework with real mini-graphics (Fig. 2, independent version)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7, 'axes.linewidth': 0.5, 'pdf.fonttype': 42})
BL, OR, GR, TE, LG = '#0072B2', '#D55E00', '#555555', '#009E73', '#F1F4F8'
W, H = 7.2, 4.15
fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 100); bg.set_ylim(0, H/W*100); bg.axis('off')
Y1 = H/W*100
def box(x, y, w, h, fc=LG, ec='#9AA7B4', lw=0.8, r=1.0, ls='-'): bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls))
def inset(x, y, w, h):
    a = fig.add_axes([x/100, y/Y1, w/100, h/Y1]); return a
def arrow(x0, y0, x1, y1, c=GR): bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, lw=1.0, color=c, shrinkA=0, shrinkB=0))
def head(x, w, n, s): bg.text(x+w/2, 49.9, f'{n}  {s}', ha='center', va='center', fontsize=8.2, fontweight='bold')
def cap(x, w, y, s, fs=6.3): bg.text(x+w/2, y, s, ha='center', va='center', fontsize=fs, linespacing=1.05, color='#222222')
PY, PH = 17.5, 30.0   # panels bottom, height
cols = [(0.5, 18.5), (21, 18.5), (41.5, 19.5), (63, 24.5), (89.5, 10)]
names = ['Data', 'Runs', 'Pairing', 'Analyses', 'Outputs']
for i, ((x, w), n) in enumerate(zip(cols, names)):
    box(x, PY, w, PH); head(x, w, i+1, n)
for (x0, w0), (x1, _) in zip(cols[:-1], cols[1:]): arrow(x0+w0+0.1, PY+PH/2, x1-0.1, PY+PH/2)
# 1 data: intersection with vehicles
a = inset(1.5, 28.3, 16.5, 17.5); a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.axis('off')
a.add_patch(Rectangle((-1, -0.17), 2, 0.34, fc='#B9C2CC', ec='none')); a.add_patch(Rectangle((-0.17, -1), 0.34, 2, fc='#B9C2CC', ec='none'))
a.plot([-1, -0.17], [0, 0], ls=(0, (3, 3)), c='white', lw=0.6); a.plot([0.17, 1], [0, 0], ls=(0, (3, 3)), c='white', lw=0.6)
a.plot([0, 0], [-1, -0.17], ls=(0, (3, 3)), c='white', lw=0.6); a.plot([0, 0], [0.17, 1], ls=(0, (3, 3)), c='white', lw=0.6)
rng = np.random.default_rng(3)
for (x, y, c) in [(-0.75, 0.05, OR), (-0.55, 0.05, BL), (-0.35, 0.05, BL), (0.7, -0.06, BL), (0.45, -0.06, OR), (0.05, 0.7, BL), (0.05, 0.45, OR), (-0.06, -0.7, BL), (-0.06, -0.45, BL), (-0.06, -0.9, OR)]:
    a.add_patch(Rectangle((x-0.07, y-0.045) if abs(y) < 0.2 else (x-0.045, y-0.07), 0.14 if abs(y) < 0.2 else 0.09, 0.09 if abs(y) < 0.2 else 0.14, fc=c, ec='none'))
a.add_patch(Rectangle((-0.99, -0.99), 1.98, 1.98, fc='none', ec=GR, lw=0.7, ls=(0, (2, 2))))
bg.text(9.75, 25.6, 'drone view of a signalised\nintersection', ha='center', va='center', fontsize=6.2, linespacing=1.05)
box(2.3, 18.4, 14.9, 3.6, fc='white'); bg.text(9.75, 20.2, 'calibrated SUMO twin', ha='center', va='center', fontsize=6.3)
# 2 runs: phase timelines
cx, cw = cols[1]
tl = [('Actuated', GR, [5, 3, 4, 3, 6, 2, 4, 3]), ('Max-Pressure', BL, [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]), ('PPO', OR, [2, 4, 3, 2, 5, 3, 2, 4, 3]), ('SAMP (proposed)', TE, [4, 2, 5, 3, 3, 2, 5, 3])]
for k, (nm, c, segs) in enumerate(tl):
    y = 41.0-k*6.0
    bg.text(cx+1.2, y+3.9, nm, ha='left', va='center', fontsize=6.7, fontweight='bold', color=c)
    tot = sum(segs); x = cx+1.4
    for j, s in enumerate(segs):
        ww = s/tot*(cw-2.8); bg.add_patch(Rectangle((x, y), ww-0.25, 2.5, fc=c, ec='none', alpha=0.95 if j % 2 == 0 else 0.45)); x += ww
    pass
bg.text(cx+cw/2, 19.6, 'signal phases over time;\n3 seeds, same demand', ha='center', va='center', fontsize=6.2, style='italic', linespacing=1.05)
# 3 pairing: dumbbells
cx, cw = cols[2]
a = inset(cx+2.5, 30.0, cw-5, 14.5); a.patch.set_alpha(0)
vals = [(8.0, 6.2, 'o'), (7.1, 4.6, 'o'), (9.0, 6.0, 'o'), (6.0, 3.7, 'o'), (7.6, 5.4, 'o'), (3.1, 4.4, 'n'), (2.4, 3.9, 'n'), (3.5, 5.2, 'n'), (2.8, 4.5, 'n')]
for i, (b, c, k) in enumerate(vals):
    col = OR if k == 'o' else BL
    a.plot([b, c], [i, i], c=col, lw=0.9, alpha=0.7); a.scatter([b], [i], s=9, c=GR, zorder=3); a.scatter([c], [i], s=9, c=col, zorder=3)
a.set_ylim(-0.8, len(vals)-0.2); a.set_xlim(1.5, 10)
a.set_yticks([]); a.set_xticks([]); [a.spines[s].set_visible(False) for s in ('top', 'right', 'left')]
a.set_xlabel('CO$_2$ of one vehicle', fontsize=6, labelpad=1)
bg.text(cx+cw/2, 45.6, '', fontsize=6)
bg.add_patch(Rectangle((cx+2.3, 24.4), 1.5, 1.5, fc=GR, ec='none')); bg.text(cx+4.4, 25.15, 'actuated', ha='left', va='center', fontsize=5.8)
bg.add_patch(Rectangle((cx+9.2, 24.4), 1.5, 1.5, fc=OR, ec='none')); bg.add_patch(Rectangle((cx+10.9, 24.4), 1.5, 1.5, fc=BL, ec='none')); bg.text(cx+13.0, 25.15, 'controller', ha='left', va='center', fontsize=5.8)
bg.text(cx+cw/2, 21.9, '', fontsize=6)
box(cx+1.5, 18.4, cw-3, 4.6, fc='white'); bg.text(cx+cw/2, 20.7, 'each vehicle against itself;\nstopper status from other seeds', ha='center', va='center', fontsize=5.8, linespacing=1.05)
bg.add_patch(Rectangle((cx+1.5, 23.4), 0, 0))
# stopper/non-stopper tags
bg.text(cx+cw-0.8, 33.3, 'stoppers', ha='right', va='center', fontsize=5.8, color=OR, fontweight='bold')
bg.text(cx+cw-0.8, 41.8, 'non-stoppers', ha='right', va='center', fontsize=5.8, color=BL, fontweight='bold')
# 4 analyses: 2x2 mini plots
cx, cw = cols[3]
def mini(px, py, pw, ph): 
    m = inset(px, py, pw, ph); [m.spines[s].set_visible(False) for s in ('top', 'right')]; m.tick_params(length=1.5, width=0.4, labelsize=5); return m
def badge(px, py, L): bg.add_patch(Rectangle((px, py), 2.4, 2.4, fc=TE, ec='none')); bg.text(px+1.2, py+1.2, L, ha='center', va='center', fontsize=6.6, color='white', fontweight='bold')
gx = [cx+4.6, cx+16.2]; gy = [35.0, 23.5]; gw, gh = 7.4, 6.6
m = mini(gx[0], gy[0], gw, gh); m.bar([0, 1], [-9.3, 7.1], color=[OR, BL], width=0.7); m.axhline(0, c='k', lw=0.4); m.set_xticks([]); m.set_yticks([]); m.spines['bottom'].set_visible(False)
badge(gx[0]-3.2, gy[0]+gh-2.2, 'A'); bg.text(gx[0]+gw/2, gy[0]-2.0, 'who gains, who pays', ha='center', va='center', fontsize=5.7, fontweight='bold')
m = mini(gx[1], gy[0], gw, gh); v = np.sort(np.r_[rng.normal(-9, 6, 66), rng.normal(6, 5, 38)]); m.bar(range(len(v)), v, color=[BL if x < 0 else OR for x in v], width=1.0)
m.axhline(0, c='k', lw=0.4); m.set_xticks([]); m.set_yticks([]); m.spines['bottom'].set_visible(False)
badge(gx[1]-3.2, gy[0]+gh-2.2, 'B'); bg.text(gx[1]+gw/2, gy[0]-2.0, 'approaches', ha='center', va='center', fontsize=5.7, fontweight='bold')
m = mini(gx[0], gy[1], gw, gh); xs = np.linspace(0, 1, 10); m.plot(xs, -9+xs*18+rng.normal(0, 0.8, 10), c=TE, lw=1.0, marker='o', ms=1.8); m.plot([0, 1], [-9, 9], c='#999999', lw=0.5, ls='--'); m.set_xticks([]); m.set_yticks([])
badge(gx[0]-3.2, gy[1]+gh-2.2, 'C'); bg.text(gx[0]+gw/2, gy[1]-2.0, '11 models + SGA', ha='center', va='center', fontsize=5.7, fontweight='bold')
m = mini(gx[1], gy[1], gw, gh); imp = [1.0, 0.8, 0.35, 0.2, 0.12]; m.barh(range(5)[::-1], imp, color=[TE, TE, '#9AA7B4', '#9AA7B4', '#9AA7B4'], height=0.7); m.set_xticks([]); m.set_yticks([]); m.spines['left'].set_color('#999999')
badge(gx[1]-3.2, gy[1]+gh-2.2, 'D'); bg.text(gx[1]+gw/2, gy[1]-2.0, 'explanations', ha='center', va='center', fontsize=5.7, fontweight='bold')
# 5 outputs
cx, cw = cols[4]
for i, s in enumerate(['gains and\ncosts', 'controller\ncomparison', 'readable\nrule', 'new\ncontroller']):
    y = 40.0-i*7.0; box(cx+0.9, y, cw-1.8, 6.1, fc='white', ec=TE, lw=1.0); bg.text(cx+cw/2, y+3.05, s, ha='center', va='center', fontsize=5.8, linespacing=1.05)
# safeguards
box(0.5, 1.0, 99, 12.2, fc='#FFF6E8', ec='#E0B070'); bg.text(4.0, 10.0, 'Safeguards against artefacts', ha='left', va='center', fontsize=7.4, fontweight='bold')
chips = ['independent baseline seeds', 'placebo (actuated vs actuated)', 'day-level bootstrap', 'time-stamped protocols', 'leakage audit L1–L6']
x = 4.0; widths = [19, 22.5, 15, 15.5, 13.5]
for s, w in zip(chips, widths):
    box(x, 2.6, w, 4.4, fc='white', ec='#E0B070', lw=0.7, r=2.0); bg.text(x+w/2, 4.8, s, ha='center', va='center', fontsize=5.9); x += w+1.2
bg.text(97.5, 10.0, 'simulation only, no field claim', ha='right', va='center', fontsize=6.2, style='italic', color='#333333')
# explanation-guided design loop: outputs back to runs
from matplotlib.patches import FancyArrowPatch as FAP
bg.add_patch(FAP((94.5, 47.6), (31.0, 47.6), connectionstyle='arc3,rad=0.16', arrowstyle='-|>', mutation_scale=9, lw=1.1, color=TE, ls=(0, (4, 2))))
bg.text(62.8, 55.0, 'explanation-guided design: the finding defines the objective of SAMP', ha='center', va='center', fontsize=6.6, style='italic', color=TE, bbox=dict(fc='white', ec='none', pad=0.8))
fig.savefig('figures/xai_fig_architecture_v3.png', dpi=300, pad_inches=0.04); fig.savefig('figures/xai_fig_architecture_v3.pdf', pad_inches=0.04)
