"""Fig. 4 (revision): how SAMP counts vehicles (schematic, not a result). Same content as make_fig_samp_schematic.py,
redrawn at the printed width (6.6 in) with 8.5-10 pt text and hatched vehicle groups that stay distinct in grayscale."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Patch
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'stix', 'hatch.linewidth': 0.7})
BL, OR, GR, TE, LG = '#0072B2', '#D55E00', '#555555', '#009E73', '#9AA7B4'
fig, ax = plt.subplots(figsize=(6.6, 3.55)); ax.set_xlim(0, 100); ax.set_ylim(-1, 50); ax.axis('off')
SL = 52.0                                   # stop line
def car(x, y, c, hatch='', w=3.6, h=2.0, ec='none'):
    ax.add_patch(Rectangle((x, y-h/2), w, h, fc=c, ec=('white' if hatch else ec), hatch=hatch, lw=0.0 if not hatch else 0.5))
def lane(y0, lab, sig, sigtxt):
    ax.add_patch(Rectangle((1, y0-2.6), SL-1, 5.2, fc='#DDE2E8', ec='none')); ax.plot([SL, SL], [y0-3.0, y0+3.0], c='k', lw=1.5)
    ax.add_patch(Rectangle((SL+0.6, y0+1.2), 2.2, 2.2, fc=sig, ec='black', lw=0.4)); ax.text(SL+1.7, y0+4.6, sigtxt, ha='center', fontsize=8.5, fontweight='bold')
    ax.text(1.5, y0+4.2, lab, fontsize=9.5, fontweight='bold')
    ax.add_patch(Rectangle((SL+3.4, y0-2.6), 11.0, 5.2, fc='#EEF1F4', ec='none')); ax.text(SL+8.9, y0-5.2, 'outgoing\nlane $o$', fontsize=8.5, ha='center', va='center', linespacing=0.95)
lane(33, 'Incoming lane $i$ of the group on green', '#2CA02C', 'G'); lane(13, 'Incoming lane of the group on red', '#D62728', 'R')
# D zone on the green lane
ax.add_patch(Rectangle((SL-20, 30.4), 20, 5.2, fc=TE, alpha=0.15, ec=TE, lw=0.9, ls='--'))
ax.annotate('', xy=(SL-20, 26.6), xytext=(SL, 26.6), arrowprops=dict(arrowstyle='<->', lw=0.8)); ax.text(SL-10, 23.4, '$D$ = 40 m', ha='center', fontsize=9)
for x in (SL-17.5, SL-11.5, SL-5.5):
    car(x, 33, TE, '////'); ax.annotate('', xy=(x+5.0, 33), xytext=(x+3.7, 33), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=TE))
for x in (4, 13, 22):
    car(x, 33, LG); ax.annotate('', xy=(x+5.0, 33), xytext=(x+3.7, 33), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=LG))
for x in (SL+4.4, SL+9.4): car(x, 33, '#BBBBBB', w=3.2)
for x in (SL-4.4, SL-8.6, SL-12.8, SL-17.0, SL-21.2): car(x, 13, OR)
car(SL+6.6, 13, '#BBBBBB', w=3.2)
ax.text(SL-10, 42.2, '$a_i$: at least 3 m/s within $D$, weight $w$\n(cutting the green would force them to stop)', ha='center', fontsize=9, color='#00664A', linespacing=1.05)
ax.text(15, 27.6, 'further away:\ncounted once in $n_i$', ha='center', fontsize=8.5, color='#444444', linespacing=1.0)
ax.text(SL-12, 6.2, 'queued vehicles: counted in $n_i$', ha='center', fontsize=8.5, color='#A84300')
# legend of vehicle groups
hs = [Patch(fc=TE, ec='white', hatch='////', label='approaching within $D$ ($a_i$)'), Patch(fc=LG, label='further away'), Patch(fc=OR, label='queued'), Patch(fc='#BBBBBB', label='on outgoing lane ($n_o$)')]
ax.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.0, -0.06), ncol=4, frameon=False, fontsize=8.5, handlelength=1.5, columnspacing=1.0, handletextpad=0.4)
# formulas box
bx0, bw = 69.0, 30.8
ax.add_patch(FancyBboxPatch((bx0, 6.5), bw, 39.5, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec='#888888', lw=0.8))
cx = bx0 + bw/2
ax.text(cx, 42.0, 'Pressure of each signal group', ha='center', fontsize=9.5, fontweight='bold')
ax.text(cx, 35.0, '$P_{\\mathrm{green}}=\\Sigma\\,[\\,n_i+(w-1)\\,a_i-n_o\\,]$', ha='center', fontsize=9.5, color='#00664A')
ax.text(cx, 28.5, '$P_{\\mathrm{red}}=\\Sigma\\,[\\,n_i-n_o\\,]$', ha='center', fontsize=9.5, color='#A84300')
ax.text(cx, 19.0, 'after the minimum green, every 10 s:\nend the green if $P_{\\mathrm{red}}>P_{\\mathrm{green}}$;\nat most 60 s of green', ha='center', fontsize=9, linespacing=1.15)
ax.text(cx, 9.5, '$w=1$ gives Max-Pressure', ha='center', fontsize=9, style='italic', color='#333333')
# Shows: Fig. 4: schematic of one green and one red approach; vehicles approaching within D of the stop line (a_i) get weight w in the pressure of the green; formulas of the two pressures.
# Methods:
# 1. Schematic, not a result: vehicle positions are illustrative.
# 2. Formulas and constants (w = 3, D = 40 m, speed of at least 3 m/s, pedestrian minimum green, 10 s decision slot, 60 s maximum green) as implemented in new_controller/samp_run.py.
fig.savefig('figures/xai_fig_samp_schematic_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print('ok')
