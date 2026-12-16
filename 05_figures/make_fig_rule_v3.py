"""Two-feature rule for the CO2 effect of Max-Pressure (Fig. 8, independent version): hand-drawn tree."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import to_rgb
from sklearn.tree import DecisionTreeRegressor
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7.5, 'pdf.fonttype': 42})
BL, OR, GR = '#0072B2', '#D55E00', '#555555'
C = pd.read_parquet('xai_compare_pairs.parquet'); P = C[C.ctrl == 'Max-Pressure']; n = len(P); leaf = max(50, n//150)
tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf*3, random_state=0).fit(P[['b_timeloss', 'b_stop']].values, P.dco2.values)
T = tr.tree_; feat = ['Baseline time loss', 'Baseline stop probability']; unit = [' s', '']
fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.set_xlim(0, 100); ax.set_ylim(-4, 58); ax.axis('off')
N = {}
def lay(i, depth, xs):
    if T.children_left[i] == -1:
        x = xs.pop(0); N[i] = (x, 8.5 if True else 0); return x
    l = lay(T.children_left[i], depth+1, xs); r = lay(T.children_right[i], depth+1, xs)
    N[i] = ((l+r)/2, 0); return (l+r)/2
xs = list(np.linspace(6.5, 93.5, 8)); lay(0, 0, xs)
ypos = {0: 50, 1: 36, 2: 36}
def depth_of(i, d=0, memo={}):
    if i == 0: return 0
    return None
dep = {0: 0}
def walk(i, d):
    dep[i] = d
    if T.children_left[i] != -1: walk(T.children_left[i], d+1); walk(T.children_right[i], d+1)
walk(0, 0)
ylev = {0: 51, 1: 38, 2: 25}; LY = 8.0
def pos(i): return N[i][0], (LY if T.children_left[i] == -1 else ylev[dep[i]])
def mean(i): return T.value[i][0][0]
def share(i): return 100*T.n_node_samples[i]/n
def fc(v, a=None):
    a = min(1, abs(v)/14); base = np.array(to_rgb(BL if v < 0 else OR)); return tuple(1-(1-base)*(0.12+0.78*a))
def elbow(p, c, label):
    (x0, y0), (x1, y1) = p, c; ym = (y0+y1)/2 - 0.5
    ax.plot([x0, x0, x1, x1], [y0-3.4, ym, ym, y1+(3.6 if T.children_left[[k for k in N if N[k][0] == x1 and pos(k) == (x1, y1)][0]] == -1 else 3.4)], c='#888888', lw=0.9, zorder=1, solid_joinstyle='round')
    ax.text((x0+x1)/2 + (-1 if x1 < x0 else 1)*0.0, ym+1.0, label, ha='center', va='bottom', fontsize=6.6, style='italic', color='#444444', bbox=dict(fc='white', ec='none', pad=0.6))
def draw(i):
    x, y = pos(i)
    if T.children_left[i] == -1:
        v = mean(i); w, h = 10.2, 12.4
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc(v), ec='#555555', lw=0.8, zorder=2))
        dark = (v < -9.5); col = 'white' if dark else '#111111'
        ax.text(x, y+2.6, f'{v:+.1f} g'.replace('-', '−'), ha='center', va='center', fontsize=8.6, fontweight='bold', color=col, zorder=3)
        ax.text(x, y-0.4, 'saves' if v < 0 else 'costs', ha='center', va='center', fontsize=6.6, style='italic', color=col, zorder=3)
        ax.text(x, y-3.5, f'{share(i):.1f}% of\nvehicles', ha='center', va='center', fontsize=6.0, linespacing=1.0, color=col, zorder=3)
    else:
        f = T.feature[i]; th = T.threshold[i]; w, h = (28.0 if i == 0 else 21.5), 6.6
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc='white', ec='#333333', lw=1.0, zorder=2))
        t = f'{th:.2f}' if (f == 1 or th < 1) else f'{th:.1f}'
        ax.text(x, y+0.9, f'{feat[f]} ≤ {t}{unit[f]}?', ha='center', va='center', fontsize=6.9, fontweight='bold', zorder=3)
        ax.text(x, y-1.8, f'{share(i):.0f}% of vehicles, mean {mean(i):+.1f} g'.replace('-', '−'), ha='center', va='center', fontsize=5.9, color='#444444', zorder=3)
        for ch, lab in ((T.children_left[i], 'yes'), (T.children_right[i], 'no')):
            elbow(pos(i), pos(ch), lab); draw(ch)
draw(0)
# legend and note
for k, (c, s) in enumerate([(BL, 'saving (lower CO$_2$)'), (OR, 'cost (higher CO$_2$)')]):
    ax.add_patch(Rectangle((0.5+k*24, -3.2), 2.6, 2.0, fc=c, ec='none')); ax.text(3.8+k*24, -2.2, s, fontsize=6.6, va='center')
ax.text(99.5, -2.2, 'leaf: mean CO$_2$ change of a vehicle under Max-Pressure; darker = larger', fontsize=6.4, ha='right', va='center', style='italic', color='#333333')
fig.savefig('figures/xai_v3_fig_rule.png', dpi=300, bbox_inches='tight', pad_inches=0.04); fig.savefig('figures/xai_v3_fig_rule.pdf', bbox_inches='tight', pad_inches=0.04)
