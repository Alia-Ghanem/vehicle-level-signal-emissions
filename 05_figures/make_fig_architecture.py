"""Architecture of the explanation framework (Fig. 2 of the independent version)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
BL, OR, GR, TE, LG = '#0072B2', '#D55E00', '#444444', '#009E73', '#EEF2F6'
fig, ax = plt.subplots(figsize=(6.6, 3.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis('off')
def box(x, y, w, h, fc=LG, ec='#9AA7B4', lw=0.8, r=1.0): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1, c=GR): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.9, color=c, shrinkA=0, shrinkB=0))
def head(x, w, label): ax.text(x+w/2, 49.3, label, ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#111111')
def t(x, y, s, fs=6.4, **k): ax.text(x, y, s, ha='center', va='center', fontsize=fs, **k)
# 1 data and twin
box(0.5, 20, 17, 28); head(0.5, 17, '1  Data')
t(9, 43.5, 'SinD drone\nrecordings', 6.8); t(9, 35.8, '39 recordings\n4 cities, 16 days', 6.2); arrow(9, 40.4, 9, 38.4); arrow(9, 33.2, 9, 31.4)
box(2.3, 22.2, 13.4, 8.8, fc='white'); t(9, 26.6, 'calibrated\nSUMO model', 6.6)
# 2 paired runs
box(20, 20, 18, 28); head(20, 18, '2  Runs')
for i, (s, c) in enumerate([('Actuated', GR), ('Max-Pressure', BL), ('PPO', OR)]):
    y = 39.2-i*8.4; box(21.5, y, 15, 7, fc='white', ec=c, lw=1.2); t(29, y+4.7, s, 6.8)
    for k in range(3): ax.add_patch(Rectangle((24.3+k*3.9, y+1.0), 3.0, 1.4, fc=c, ec='none', alpha=0.85))
t(29, 21.4, '3 seeds, same demand', 5.8, style='italic', color='#333333')
# 3 pairing
box(41, 20, 19, 28); head(41, 19, '3  Pairing')
t(50.5, 43.5, r'$\Delta_i$ = controller$_i$ $-$ actuated$_i$', 5.9); t(50.5, 39.6, 'CO$_2$, delay, stopped time', 6)
box(42.6, 28.4, 15.8, 7.4, fc='white'); t(50.5, 32.1, 'baseline status from\nthe other two seeds', 6.1)
for j, (s, c) in enumerate([('stopper', OR), ('non-stopper', BL)]):
    ax.add_patch(Rectangle((42.6, 21.6+j*3.6), 15.8, 3.0, fc=c, ec='none', alpha=0.92)); t(50.5, 23.1+j*3.6, s, 6, color='white', fontweight='bold')
# 4 analyses
box(63, 6, 24, 42); head(63, 24, '4  Analyses')
for i, (k, ti, s) in enumerate([('A', 'Who gains, who pays', 'by status, with placebo'), ('B', 'Approaches', 'redistribution, noise level'), ('C', 'Ranking vehicles', '11 models, 2-feature rule'), ('D', 'Explaining', 'SHAP, permutation, EBM')]):
    y = 37.2-i*10; box(64.4, y, 21.2, 8.6, fc='white'); ax.add_patch(Rectangle((64.4, y), 3.2, 8.6, fc=TE, ec='none')); t(66, y+4.3, k, 8, color='white', fontweight='bold')
    t(77.1, y+5.8, ti, 6.7, fontweight='bold'); t(77.1, y+2.6, s, 5.9, color='#333333')
# 5 outputs
box(90, 20, 9.8, 28); head(90, 9.8, '5  Outputs')
for i, s in enumerate(['gains and\ncosts', 'algorithm\ncompare', 'ranking\nand rule', 'design\nguidance']):
    y = 41-i*6.9; box(91, y, 7.8, 5.6, fc='white', ec=TE, lw=1.0); t(94.9, y+2.8, s, 5.8)
for x0, x1 in [(17.6, 19.8), (38.4, 40.8), (60.4, 62.8), (87.4, 89.8)]: arrow(x0, 34, x1, 34)
# safeguards
box(0.5, 1.0, 59.5, 13.5, fc='#FFF6E8', ec='#E0B070'); t(30.2, 11.0, 'Safeguards against artefacts', 7.2, fontweight='bold')
t(30.2, 6.4, 'independent baseline  ·  placebo  ·  day-level bootstrap\ntime-stamped protocols  ·  leakage audit', 6.2)
arrow(60.2, 7.5, 62.8, 7.5, c='#C08020'); t(94.9, 10, 'simulation only,\nno field claim', 5.8, style='italic', color='#333333')
fig.savefig('figures/xai_fig_architecture.png', dpi=300, bbox_inches='tight', pad_inches=0.04); fig.savefig('figures/xai_fig_architecture.pdf', bbox_inches='tight', pad_inches=0.04)
