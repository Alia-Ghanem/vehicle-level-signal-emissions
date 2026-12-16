"""Fig. 1 (design, illustrated) and Fig. R (related-work positioning). Time-space panels are schematic (hand-set signal times); thumbnails use the real results."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Wedge, Ellipse
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, RD, TE, GN = '#0072B2', '#D55E00', '#555555', '#CC3311', '#009E73', '#2E9E5B'

def traj(arr_t, green, T=90, d0=170, v0=13.0, a=1.6, b=2.0, dt=0.25):
    """Simple car-following towards a stop line at x=0 (schematic): returns (t, x, stopped)."""
    n = len(arr_t); ts = np.arange(0, T, dt); X = np.full((n, len(ts)), np.nan); stopped = np.zeros(n, bool)
    for i, ta in enumerate(arr_t):
        x, v = d0, v0
        for k, t in enumerate(ts):
            if t < ta: continue
            isg = any(g0 <= t < g1 for g0, g1 in green)
            xs = None
            if not isg and x > -0.5: xs = 0.0
            if i > 0 and not np.isnan(X[i-1, k-1]) and X[i-1, k-1] > -0.5:
                xs = X[i-1, k-1] + 7.5 if xs is None else max(xs, X[i-1, k-1] + 7.5)
            lim = v0
            if xs is not None:
                room = x - xs
                lim = 0.0 if room < 0.8 else min(v0, np.sqrt(2*0.8*b*(room-0.8)))
            v = min(v + a*dt, lim) if v < lim else max(v - b*dt, lim)
            if v < 0.3 and lim == 0.0: stopped[i] = True
            x = max(x - v*dt, -25.0); X[i, k] = x
            if x <= -25: break
    return ts, X, stopped

def ts_panel(ax, arr_t, green, title=None, ylab=False, show_t=False):
    ts, X, st = traj(arr_t, green)
    for g0, g1 in green: ax.axvspan(g0, g1, ymin=0, ymax=0.06, color=GN, lw=0)
    ax.axhline(0, color='black', lw=0.7)
    for i in range(len(arr_t)):
        ax.plot(ts, X[i], color=OR if st[i] else BL, lw=1.4, solid_capstyle='round')
    ax.set_ylim(-26, 175); ax.set_xlim(0, 90); ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values(): s.set_visible(False)
    # red band = not green
    rng = [(0, 90)]
    gs = sorted(green); prev = 0
    for g0, g1 in gs:
        if g0 > prev: ax.axvspan(prev, g0, ymin=0, ymax=0.06, color=RD, lw=0)
        prev = g1
    if prev < 90: ax.axvspan(prev, 90, ymin=0, ymax=0.06, color=RD, lw=0)
    if title: ax.set_title(title, fontsize=8.5, fontweight='bold', pad=3)
    return st

fig = plt.figure(figsize=(7.6, 4.1))
W = 0.185
# ---- left: intersection schematic
axL = fig.add_axes([0.0, 0.08, 0.215, 0.82]); axL.set_xlim(-6, 6); axL.set_ylim(-6.7, 6.9); axL.axis('off'); axL.set_aspect('equal')
axL.add_patch(Rectangle((-6, -1.1), 12, 2.2, fc='#D9DEE3', ec='none')); axL.add_patch(Rectangle((-1.1, -6.2), 2.2, 12.4, fc='#D9DEE3', ec='none'))
for x0 in (-6, 1.1): axL.plot([x0, x0+4.9], [0, 0], color='white', lw=0.8, ls=(0, (4, 3)))
for y0 in (-6.2, 1.1): axL.plot([0, 0], [y0, y0+5.1], color='white', lw=0.8, ls=(0, (4, 3)))
def car(x, y, ang, c):
    w, h = 1.05, 0.55
    r = Rectangle((-w/2, -h/2), w, h, fc=c, ec='white', lw=0.5, transform=matplotlib.transforms.Affine2D().rotate_deg(ang).translate(x, y) + axL.transData); axL.add_patch(r)
for k, c in enumerate([OR, OR, BL, OR]): car(-1.9 - 1.25*k, -0.55, 0, c)           # west arm queue (stoppers)
for k, c in enumerate([BL, BL, OR]): car(0.55, -1.9 - 1.25*k, 90, c)               # south arm
for k, c in enumerate([BL, OR]): car(1.9 + 1.25*k, 0.55, 0, c)
for k, c in enumerate([BL]): car(-0.55, 1.9 + 1.25*k, 90, c)
for (x, y) in [(-1.5, 1.5), (1.5, -1.5)]: axL.add_patch(Circle((x, y), 0.22, fc=RD, ec='black', lw=0.4))
for (x, y) in [(1.5, 1.5), (-1.5, -1.5)]: axL.add_patch(Circle((x, y), 0.22, fc=GN, ec='black', lw=0.4))
axL.text(0, 6.45, 'Signalised intersection\n(SinD, 4 cities)', ha='center', va='center', fontsize=8.2, fontweight='bold')
axL.text(0, -6.55, '39 held-out recordings\nsame demand and scheduled departures', ha='center', va='center', fontsize=7.4, color=GR)
# ---- middle: 2x2 time-space
axs = [[fig.add_axes([0.275 + c*0.205, 0.54 - r*0.42, W, 0.34]) for c in range(2)] for r in range(2)]
A_arr = [2, 9, 16, 24, 31]; A_act = [(0, 32), (66, 90)]; A_ctl = [(0, 48), (72, 90)]
B_arr = [28, 38, 47]; B_act = [(34, 62)]; B_ctl = [(50, 68)]
s_aa = ts_panel(axs[0][0], A_arr, A_act, 'Actuated control'); s_ac = ts_panel(axs[0][1], A_arr, A_ctl, 'Digital-twin controller')
s_ba = ts_panel(axs[1][0], B_arr, B_act); s_bc = ts_panel(axs[1][1], B_arr, B_ctl)
axs[0][0].set_ylabel('Approach A', fontsize=8.2, fontweight='bold'); axs[1][0].set_ylabel('Approach B', fontsize=8.2, fontweight='bold')
for ax in (axs[0][0], axs[1][0]): ax.set_yticks([])
axs[1][0].set_xlabel('time \u2192', fontsize=7, color=GR, labelpad=1); axs[1][1].set_xlabel('time \u2192', fontsize=7, color=GR, labelpad=1)
axs[0][1].text(89, 172, 'stopped before,\nnow pass without\nstopping', fontsize=6.6, color=BL, ha='right', va='top', style='italic')
axs[1][1].text(1, 120, 'passed\nbefore,\nnow stops', fontsize=6.6, color=OR, ha='left', va='top', style='italic')
lx = 0.275
for c, t in [(BL, 'does not stop'), (OR, 'stops'), (GN, 'green'), (RD, 'red')]:
    fig.patches.append(Rectangle((lx, 0.025), 0.011, 0.02, fc=c, ec='none', transform=fig.transFigure)); fig.text(lx+0.016, 0.035, t, fontsize=7, va='center'); lx += 0.016 + 0.0078*len(t) + 0.025
fig.text(0.275, 0.945, 'Same vehicles and scheduled departures in both runs; each vehicle is compared with itself', fontsize=7.6, va='center', ha='left', color=GR)
fig.text(0.78, 0.945, '\u0394 = controller \u2212 actuated, per vehicle', fontsize=7.6, va='center', ha='left', color=GR)
# ---- right: three analyses with real data
d = pd.read_csv('xai_decomposition.csv', index_col=0)
a1 = fig.add_axes([0.78, 0.60, 0.205, 0.26]); keys = ['stoppers_pct_total', 'non_pct_total', 'net_pct']
v = [d.loc[k, 'estimate'] for k in keys]; lo = [d.loc[k, 'ci_low'] for k in keys]; hi = [d.loc[k, 'ci_high'] for k in keys]
a1.bar(range(3), v, color=[BL, OR, GR], width=0.6, zorder=2); a1.errorbar(range(3), v, yerr=[np.array(v)-np.array(lo), np.array(hi)-np.array(v)], fmt='none', ecolor='black', capsize=2, lw=0.7)
a1.axhline(0, color='black', lw=0.6); a1.set_xticks(range(3)); a1.set_xticklabels(['stoppers', 'non-stoppers', 'net'], fontsize=7); a1.set_yticks([-10, 0, 5, 10] if False else [-10, 0, 10]); a1.tick_params(labelsize=6.5, length=2)
a1.set_ylabel('CO$_2$ (% of total)', fontsize=7); [a1.spines[s].set_visible(False) for s in ('top', 'right')]; a1.set_ylim(-14, 12)
a1.set_title('1  Who gains, who pays', fontsize=8.2, fontweight='bold', loc='left', pad=3)
Pb = pd.read_csv('xai_approach_level.csv').sort_values('pct').reset_index(drop=True)
a2 = fig.add_axes([0.745, 0.13, 0.11, 0.30]); cl = [BL if (p < 0 and t < -1.96) else '#9DB7CC' if p < 0 else OR if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
a2.bar(Pb.index, Pb.pct, color=cl, width=0.9); a2.axhline(0, color='black', lw=0.5); a2.set_xticks([]); a2.tick_params(labelsize=6.5, length=2); a2.set_ylabel('% CO$_2$', fontsize=7); a2.set_xlabel('106 approaches', fontsize=6.5, labelpad=1)
[a2.spines[s].set_visible(False) for s in ('top', 'right')]; a2.set_title('2  Approaches', fontsize=8.2, fontweight='bold', loc='left', pad=3)
lift = pd.read_csv('xai_vehicle_lift.csv'); a3 = fig.add_axes([0.905, 0.13, 0.085, 0.30])
a3.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=2.5, lw=1); a3.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=2, lw=0.7); a3.axhline(0, color='black', lw=0.5)
a3.set_xticks([1, 10]); a3.tick_params(labelsize=6.5, length=2); a3.set_ylabel('g per vehicle', fontsize=7); a3.set_xlabel('decile', fontsize=6.5, labelpad=0)
[a3.spines[s].set_visible(False) for s in ('top', 'right')]; a3.set_title('3  Ranking', fontsize=8.2, fontweight='bold', loc='left', pad=3)
for (p0, p1) in [((0.218, 0.48), (0.268, 0.48)), ((0.69, 0.48), (0.735, 0.48))]:
    fig.patches.append(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=11, lw=1.2, color=GR, transform=fig.transFigure))
fig.text(0.712, 0.52, '', fontsize=6)
fig.savefig('figures/xai_fig1_design.png', dpi=300); fig.savefig('figures/xai_fig1_design.pdf')
print('fig1 ok')

# ---------------- Fig. 2: positioning of the related work (matrix)
rows = [('RL for signal control (survey)', 'Wei et al. 2021', [0, 0, 0, 0, 0, 0]),
        ('Emission-oriented control and assessment', 'Kovari 2021; Agand 2023; Haydari 2021; Wu 2025', [2, 0, 0, 0, 0, 0]),
        ('Equitable delay control', 'Liang 2020 (delay among vehicles)', [0, 1, 0, 0, 0, 0]),
        ('Interpretable RL, programmatic policies', 'Rizzo 2019; Glanois 2024; Gu 2024', [0, 0, 2, 0, 0, 0]),
        ('Causal ML, heterogeneous effects', 'Athey and Imbens 2016; K\u00fcnzel 2019', [0, 0, 0, 1, 0, 0]),
        ('Attribution and validation methods', 'Lundberg 2017, 2020; Roberts 2017', [0, 0, 0, 0, 0, 2]),
        ('This paper', 'paired counterfactual, vehicle and approach level', [2, 2, 0, 2, 2, 2])]
cols = ['Reports the\nemission\nchange', 'Spread across\nvehicles or\napproaches', 'Explains the\ncontroller\u2019s\ndecision', 'Counterfactual\neffect per\nvehicle', 'Status free of\nregression to\nthe mean', 'Explains a\nmodel of the\neffect']
fig, ax = plt.subplots(figsize=(7.4, 3.5)); ax.set_xlim(0, 11.0); ax.set_ylim(-0.2, len(rows)+1.6); ax.axis('off'); ax.invert_yaxis()
x0 = 4.75; dx = 1.12
for j, c in enumerate(cols): ax.text(x0 + j*dx, 0.62, c, ha='center', va='center', fontsize=6.5, fontweight='bold', linespacing=1.15)
ax.plot([0, 11.0], [1.25, 1.25], color='black', lw=0.7)
for i, (name, ref, v) in enumerate(rows):
    y = 1.25 + 0.5 + i*0.82; last = i == len(rows)-1
    if last: ax.add_patch(FancyBboxPatch((0.02, y-0.4), 10.95, 0.8, boxstyle='round,pad=0.01,rounding_size=0.06', fc='#EAF2F8', ec=BL, lw=1.0))
    ax.text(0.12, y-0.1, name, fontsize=7.4, va='center', fontweight='bold' if last else 'normal')
    ax.text(0.12, y+0.19, ref, fontsize=6.2, va='center', color=GR, style='italic')
    for j, s_ in enumerate(v):
        x = x0 + j*dx
        if s_ == 2: ax.add_patch(Ellipse((x, y), 0.34, 0.34*1.9, fc=BL, ec='black', lw=0.4))
        elif s_ == 1: ax.add_patch(Ellipse((x, y), 0.34, 0.34*1.9, fc='#9CC7E3', ec=BL, lw=0.8))
        else: ax.add_patch(Ellipse((x, y), 0.34, 0.34*1.9, fc='white', ec='#BBBBBB', lw=0.6))
    if i < len(rows)-2: ax.plot([0, 11.0], [y+0.41, y+0.41], color='#DDDDDD', lw=0.5)
ly = 1.25 + 0.5 + len(rows)*0.82 + 0.1
for k, (txt, st) in enumerate([('a main aim of the work', 2), ('partly (delay only; estimated)', 1), ('not a focus', 0)]):
    x = 3.6 + k*2.6
    if st == 2: ax.add_patch(Ellipse((x, ly), 0.26, 0.26*1.9, fc=BL, ec='black', lw=0.4))
    elif st == 1: ax.add_patch(Ellipse((x, ly), 0.26, 0.26*1.9, fc='#9CC7E3', ec=BL, lw=0.8))
    else: ax.add_patch(Ellipse((x, ly), 0.26, 0.26*1.9, fc='white', ec='#BBBBBB', lw=0.6))
    ax.text(x+0.22, ly, txt, fontsize=6.8, va='center', color=GR)
fig.savefig('figures/xai_fig_related.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig_related.pdf', bbox_inches='tight'); print('related ok')

# ---------------- Fig. 3: decomposition, real controller and matched random-hold null
import os
if os.path.exists('xai_null_decomposition.csv'):
    d = pd.read_csv('xai_null_decomposition.csv', header=[0, 1], index_col=0)
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    keys = ['stoppers_pct_total', 'non_pct_total', 'net_pct']; lab = ['Baseline stoppers\n(59% of vehicles)', 'Baseline non-stoppers\n(41% of vehicles)', 'Net']
    w = 0.34
    for off, who, col, hatch in [(-w/2, 'real', None, None), (w/2, 'null', '#B9B9B9', '///')]:
        v = np.array([d.loc[k, (who, 'estimate')] for k in keys]); lo = np.array([d.loc[k, (who, 'ci_low')] for k in keys]); hi = np.array([d.loc[k, (who, 'ci_high')] for k in keys])
        cols = [BL, OR, GR] if who == 'real' else [col]*3
        bars = ax.bar(np.arange(3)+off, v, width=w*0.95, color=cols, hatch=hatch, edgecolor='white' if who == 'real' else '#777777', lw=0.5, zorder=2, label='Digital-twin controller' if who == 'real' else 'Random holds (same number and length)')
        ax.errorbar(np.arange(3)+off, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.5, lw=0.7, zorder=3)
        for i, x in enumerate(v): ax.text(i+off, (hi[i]+0.5) if x > 0 else (lo[i]-0.5), f'{x:+.1f}'.replace('-', '−'), ha='center', va='bottom' if x > 0 else 'top', fontsize=7, fontweight='bold')
    ax.axhline(0, color='black', lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylabel('Change in CO$_2$ (% of total baseline CO$_2$)', fontsize=8)
    ax.set_ylim(-15, 14); ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    ax.legend(frameon=False, fontsize=7, loc='lower right', handlelength=1.6)
    fig.savefig('figures/xai_fig2_decomposition.png', dpi=300, bbox_inches='tight'); fig.savefig('figures/xai_fig2_decomposition.pdf', bbox_inches='tight'); print('fig decomposition+null ok')
