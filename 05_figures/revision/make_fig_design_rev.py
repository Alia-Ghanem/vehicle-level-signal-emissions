"""Fig. 3 (revision): paired design, illustrated. Same content as make_fig_design_v2.py, re-laid out at the printed width
(6.6 in) in two rows so that all text is 8.5-10 pt and nothing is cut off; line styles and hatches keep the groups apart in grayscale.
Time-space panels are schematic (hand-set signal times); the three lower panels use the real Max-Pressure results."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Patch
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'hatch.linewidth': 0.7})
BL, OR, GR, RD, TE, GN, LB = '#0072B2', '#D55E00', '#555555', '#CC3311', '#009E73', '#2E9E5B', '#9DB7CC'

def traj(arr_t, green, T=90, d0=170, v0=13.0, a=1.6, b=2.0, dt=0.25):
    """Simple car-following towards a stop line at x=0 (schematic): returns (t, x, stopped). Unchanged from make_fig_design_v2.py."""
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

def ts_panel(ax, arr_t, green, title=None):
    ts, X, st = traj(arr_t, green)
    prev = 0
    for g0, g1 in sorted(green):
        if g0 > prev: ax.axvspan(prev, g0, ymin=0, ymax=0.075, fc=RD, ec='white', hatch='////', lw=0)
        ax.axvspan(g0, g1, ymin=0, ymax=0.075, color=GN, lw=0); prev = g1
    if prev < 90: ax.axvspan(prev, 90, ymin=0, ymax=0.075, fc=RD, ec='white', hatch='////', lw=0)
    ax.axhline(0, color='black', lw=0.7)
    for i in range(len(arr_t)):
        ax.plot(ts, X[i], color=OR if st[i] else BL, lw=1.5, ls=(0, (3.5, 1.6)) if st[i] else '-', solid_capstyle='round')
    ax.set_ylim(-26, 178); ax.set_xlim(0, 90); ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=9.5, fontweight='bold', pad=3)
    return st

fig = plt.figure(figsize=(6.6, 5.9))
fig.text(0.5, 0.982, 'Same vehicles and departures in both runs; each vehicle is compared with itself', ha='center', va='center', fontsize=9, color='#333333')
fig.text(0.5, 0.955, 'Δ = controller − actuated, per vehicle', ha='center', va='center', fontsize=9, color='#333333', style='italic')
# ---- top left: intersection schematic
axL = fig.add_axes([0.0, 0.50, 0.29, 0.43]); axL.set_xlim(-6, 6); axL.set_ylim(-7.0, 7.2); axL.axis('off'); axL.set_aspect('equal')
axL.add_patch(Rectangle((-6, -1.1), 12, 2.2, fc='#D9DEE3', ec='none')); axL.add_patch(Rectangle((-1.1, -5.2), 2.2, 10.4, fc='#D9DEE3', ec='none'))
for x0 in (-6, 1.1): axL.plot([x0, x0+4.9], [0, 0], color='white', lw=0.8, ls=(0, (4, 3)))
for y0 in (-5.2, 1.1): axL.plot([0, 0], [y0, y0+4.1], color='white', lw=0.8, ls=(0, (4, 3)))
def car(x, y, ang, c):
    w, h = 1.05, 0.55
    r = Rectangle((-w/2, -h/2), w, h, fc=c, ec='white', lw=0.5, hatch='////' if c == OR else None,
                  transform=matplotlib.transforms.Affine2D().rotate_deg(ang).translate(x, y) + axL.transData); axL.add_patch(r)
for k, c in enumerate([OR, OR, BL, OR]): car(-1.9 - 1.0*k, -0.55, 0, c)
for k, c in enumerate([BL, BL, OR]): car(0.55, -1.9 - 1.1*k, 90, c)
for k, c in enumerate([BL, OR]): car(1.9 + 1.25*k, 0.55, 0, c)
for k, c in enumerate([BL]): car(-0.55, 1.9 + 1.25*k, 90, c)
for (x, y) in [(-1.5, 1.5), (1.5, -1.5)]: axL.add_patch(Circle((x, y), 0.22, fc=RD, ec='black', lw=0.4))
for (x, y) in [(1.5, 1.5), (-1.5, -1.5)]: axL.add_patch(Circle((x, y), 0.22, fc=GN, ec='black', lw=0.4))
axL.text(0, 6.35, 'Signalised intersection\n(SinD, 4 cities)', ha='center', va='center', fontsize=9.5, fontweight='bold', linespacing=1.0)
axL.text(0, -6.35, '39 held-out recordings;\nsame demand, same departures', ha='center', va='center', fontsize=8.5, color='#333333', linespacing=1.0)
# ---- top right: 2x2 time-space diagrams (schematic)
W, Hh = 0.315, 0.165
axs = [[fig.add_axes([0.345 + c*0.33, 0.735 - r*0.215, W, Hh]) for c in range(2)] for r in range(2)]
A_arr = [2, 9, 16, 24, 31]; A_act = [(0, 32), (66, 90)]; A_ctl = [(0, 48), (72, 90)]
B_arr = [28, 38, 47]; B_act = [(34, 62)]; B_ctl = [(50, 68)]
ts_panel(axs[0][0], A_arr, A_act, 'Actuated control'); ts_panel(axs[0][1], A_arr, A_ctl, 'Another controller')
ts_panel(axs[1][0], B_arr, B_act); ts_panel(axs[1][1], B_arr, B_ctl)
axs[0][0].set_ylabel('Approach A', fontsize=9.5, fontweight='bold', labelpad=2); axs[1][0].set_ylabel('Approach B', fontsize=9.5, fontweight='bold', labelpad=2)
axs[1][0].set_xlabel('time →', fontsize=8.5, color='#333333', labelpad=1); axs[1][1].set_xlabel('time →', fontsize=8.5, color='#333333', labelpad=1)
axs[0][1].text(89, 176, 'stopped before,\nnow pass\nwithout stopping', fontsize=8.5, color=BL, ha='right', va='top', style='italic', linespacing=0.95)
axs[1][1].text(1, 176, 'passed before,\nnow stops', fontsize=8.5, color='#A84300', ha='left', va='top', style='italic', linespacing=0.95)
hl = [Line2D([], [], color=BL, lw=1.5, label='does not stop in this run'), Line2D([], [], color=OR, lw=1.5, ls=(0, (3.5, 1.6)), label='stops in this run'),
      Patch(fc=GN, label='green'), Patch(fc=RD, ec='white', hatch='////', label='red')]
fig.legend(handles=hl, loc='center', bbox_to_anchor=(0.66, 0.475), ncol=4, frameon=False, fontsize=8.5, handlelength=2.0, columnspacing=1.0, handletextpad=0.4)
# ---- separator and heading of the lower row
fig.add_artist(Line2D([0.03, 0.97], [0.445, 0.445], color='#BBBBBB', lw=0.6))
fig.text(0.5, 0.418, 'Three analyses of the paired differences (Max-Pressure, held-out results)', ha='center', va='center', fontsize=9.5, fontweight='bold')
# ---- lower row: real results
d = pd.read_csv('xai_pipe_mp_decomposition.csv', index_col=0)
a1 = fig.add_axes([0.105, 0.08, 0.225, 0.265]); keys = ['stoppers_pct_total', 'non_pct_total', 'net_pct']
v = np.array([d.loc[k, 'estimate'] for k in keys]); lo = np.array([d.loc[k, 'ci_low'] for k in keys]); hi = np.array([d.loc[k, 'ci_high'] for k in keys])
for j, (fc, hat, ec) in enumerate([(BL, '', 'black'), ('white', '////', OR), (GR, '..', 'black')]):
    a1.bar(j, v[j], 0.62, color=fc, hatch=hat, edgecolor=ec, lw=0.7, zorder=2)
a1.errorbar(range(3), v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.2, lw=0.8, zorder=3)
a1.axhline(0, color='black', lw=0.6); a1.set_xticks(range(3)); a1.set_xticklabels(['stoppers', 'non-\nstoppers', 'net'], fontsize=8.5); a1.set_yticks([-10, 0, 10]); a1.tick_params(labelsize=8.5, length=2)
a1.set_ylabel('CO$_2$ change\n(% of baseline total)', fontsize=8.5); [a1.spines[s].set_visible(False) for s in ('top', 'right')]; a1.set_ylim(-14, 12)
a1.set_title('(1) Gains and costs by status', fontsize=9.5, fontweight='bold', loc='left', pad=4, x=-0.35)
Pb = pd.read_csv('xai_pipe_mp_approach_level.csv').sort_values('pct').reset_index(drop=True)
a2 = fig.add_axes([0.445, 0.08, 0.215, 0.265]); cl = [BL if (p < 0 and t < -1.96) else LB if p < 0 else OR if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
a2.bar(Pb.index, Pb.pct, color=cl, width=0.9); a2.axhline(0, color='black', lw=0.5); a2.set_xticks([]); a2.tick_params(labelsize=8.5, length=2); a2.set_ylabel('CO$_2$ change (%)', fontsize=8.5)
a2.set_xlabel('approaches, ordered', fontsize=8.5, labelpad=2); [a2.spines[s].set_visible(False) for s in ('top', 'right')]; a2.set_title('(2) Approaches', fontsize=9.5, fontweight='bold', loc='left', pad=4)
lift = pd.read_csv('xai_pipe_mp_vehicle_lift.csv'); a3 = fig.add_axes([0.78, 0.08, 0.2, 0.265])
a3.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=3.5, lw=1.2, label='observed'); a3.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=3, lw=0.9, label='predicted'); a3.axhline(0, color='black', lw=0.5)
a3.set_xticks([1, 5, 10]); a3.tick_params(labelsize=8.5, length=2); a3.set_ylabel('g per vehicle', fontsize=8.5, labelpad=1); a3.set_xlabel('decile of predicted effect', fontsize=8.5, labelpad=2)
a3.legend(frameon=False, fontsize=8, loc='upper left', handlelength=1.8, borderaxespad=0.1)
[a3.spines[s].set_visible(False) for s in ('top', 'right')]; a3.set_title('(3) Ranking of vehicles', fontsize=9.5, fontweight='bold', loc='left', pad=4, x=-0.12)
print('decomposition used:', dict(zip(keys, np.round(v, 2))), 'approaches:', len(Pb))
# Shows: Fig. 3: paired design. Top: intersection schematic and schematic time-space diagrams of two approaches under actuated control and another controller.
# Bottom: real Max-Pressure results: CO2 change of baseline stoppers, non-stoppers and net; approach-level changes; observed vs predicted change by decile.
# Methods:
# 1. Top panels are schematic: trajectories come from a simple car-following rule with hand-set signal times (traj() above).
# 2. Panel (1): paired change in % of the total baseline CO2 with 95% day-level bootstrap intervals (xai_pipe_mp_decomposition.csv).
# 3. Panel (2): approach-level paired change; dark bars have |t| > 1.96 (xai_pipe_mp_approach_level.csv).
# 4. Panel (3): out-of-fold LightGBM predictions grouped in deciles, observed and predicted means (xai_pipe_mp_vehicle_lift.csv).
fig.savefig('figures/xai_v2_fig_design_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print('ok')
