"""Fig. 9 (revision): two-feature rule for the CO2 effect of Max-Pressure, same tree as make_fig_rule_v3.py
(depth 3, same data, same settings), redrawn at the printed width (6.6 in) with 8.5-10 pt text."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import to_rgb
from sklearn.tree import DecisionTreeRegressor
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'pdf.fonttype': 42})
BL, OR, GR = '#0072B2', '#D55E00', '#555555'
C = pd.read_parquet('xai_compare_pairs.parquet'); P = C[C.ctrl == 'Max-Pressure']; n = len(P); leaf = max(50, n//150)
tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf*3, random_state=0).fit(P[['b_timeloss', 'b_stop']].values, P.dco2.values)
T = tr.tree_; feat = ['Baseline time loss', 'Baseline stop probability']; unit = [' s', '']
fig, ax = plt.subplots(figsize=(6.6, 4.9)); ax.set_xlim(0, 100); ax.set_ylim(-9, 66); ax.axis('off')
N = {}
def lay(i, xs):
    if T.children_left[i] == -1:
        x = xs.pop(0); N[i] = x; return x
    l = lay(T.children_left[i], xs); r = lay(T.children_right[i], xs); N[i] = (l+r)/2; return N[i]
nleaf = int((T.children_left == -1).sum()); lay(0, list(np.linspace(6.2, 93.8, nleaf)))
dep = {}
def walk(i, d):
    dep[i] = d
    if T.children_left[i] != -1: walk(T.children_left[i], d+1); walk(T.children_right[i], d+1)
walk(0, 0)
ylev = {0: 58, 1: 43, 2: 28}; LY = 9.0; LH, NH = 14.0, 9.2
def isleaf(i): return T.children_left[i] == -1
def pos(i): return N[i], (LY if isleaf(i) else ylev[dep[i]])
def mean(i): return T.value[i][0][0]
def share(i): return 100*T.n_node_samples[i]/n
def fc(v):
    a = min(1, abs(v)/14); base = np.array(to_rgb(BL if v < 0 else OR)); return tuple(1-(1-base)*(0.12+0.78*a))
def elbow(i, ch, label):
    (x0, y0), (x1, y1) = pos(i), pos(ch); top = y1 + (LH if isleaf(ch) else NH)/2; ym = (y0 - NH/2 + top)/2
    ax.plot([x0, x0, x1, x1], [y0-NH/2, ym, ym, top], c='#888888', lw=0.9, zorder=1, solid_joinstyle='round')
    ax.text((x0+x1)/2, ym+0.5, label, ha='center', va='bottom', fontsize=8.5, style='italic', color='#333333', bbox=dict(fc='white', ec='none', pad=0.5))
def num(v, fmt='+.1f'): return format(v, fmt).replace('-', '−')
def draw(i):
    x, y = pos(i)
    if isleaf(i):
        v = mean(i); w = 11.4
        ax.add_patch(FancyBboxPatch((x-w/2, y-LH/2), w, LH, boxstyle='round,pad=0,rounding_size=1.0', fc=fc(v), ec='#555555', lw=0.8, zorder=2))
        col = 'white' if v < -9.5 else '#111111'
        ax.text(x, y+3.6, num(v) + ' g', ha='center', va='center', fontsize=10, fontweight='bold', color=col, zorder=3)
        ax.text(x, y+0.2, 'saves' if v < 0 else 'costs', ha='center', va='center', fontsize=8.5, style='italic', color=col, zorder=3)
        ax.text(x, y-3.7, f'{share(i):.1f}% of\nvehicles', ha='center', va='center', fontsize=8.5, linespacing=0.95, color=col, zorder=3)
    else:
        f = T.feature[i]; th = T.threshold[i]; w = 37.0 if i == 0 else 23.4
        ax.add_patch(FancyBboxPatch((x-w/2, y-NH/2), w, NH, boxstyle='round,pad=0,rounding_size=1.0', fc='white', ec='#333333', lw=1.0, zorder=2))
        t = f'{th:.2f}' if (f == 1 or th < 1) else f'{th:.1f}'
        q = f'{feat[f]} ≤ {t}{unit[f]}?' if i == 0 else f'{feat[f]}\n≤ {t}{unit[f]}?'
        ax.text(x, y+(1.5 if i == 0 else 1.9), q, ha='center', va='center', fontsize=9, fontweight='bold', zorder=3, linespacing=0.95)
        lab = f'{share(i):.0f}% of vehicles, mean {num(mean(i))} g' if i == 0 else f'{share(i):.0f}%, mean {num(mean(i))} g'
        ax.text(x, y-(2.2 if i == 0 else 3.0), lab, ha='center', va='center', fontsize=8.5, color='#333333', zorder=3)
        for ch, lab in ((T.children_left[i], 'yes'), (T.children_right[i], 'no')):
            elbow(i, ch, lab); draw(ch)
draw(0)
for k, (c, s) in enumerate([(BL, 'saving (lower CO$_2$)'), (OR, 'cost (higher CO$_2$)')]):
    ax.add_patch(Rectangle((0.5+k*30, -5.0), 2.8, 2.3, fc=c, ec='none')); ax.text(4.0+k*30, -3.85, s, fontsize=9, va='center')
ax.text(99.5, -3.85, 'darker fill = larger change', fontsize=9, ha='right', va='center', style='italic', color='#333333')
ax.text(0.5, -8.0, 'Mean CO$_2$ change of a vehicle under Max-Pressure (controller minus actuated); % = share of vehicles.', fontsize=9, ha='left', va='center', style='italic', color='#333333')
for i in range(T.node_count):
    if isleaf(i): print('leaf', round(mean(i), 2), round(share(i), 1))
# Shows: Fig. 9: depth-3 regression tree on baseline time loss and baseline stop probability for the per-vehicle CO2 change under Max-Pressure; leaves give mean change in g and share of vehicles.
# Methods:
# 1. Paired Max-Pressure vehicles from xai_compare_pairs.parquet (39 held-out recordings, seeds 0-2).
# 2. Regression tree (scikit-learn, depth 3, minimum leaf of 3 x max(50, n/150) vehicles, random_state 0) on two baseline features, as in make_fig_rule_v3.py.
# 3. Leaf fill: blue for savings, orange for costs, darker for larger magnitudes.
fig.savefig('figures/xai_v3_fig_rule_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print('ok')
