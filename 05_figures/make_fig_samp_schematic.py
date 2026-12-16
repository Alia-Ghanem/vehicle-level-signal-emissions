"""Fig. 4: how SAMP counts vehicles (schematic, not a result)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 7.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'stix'})
BL, OR, GR, TE = '#0072B2', '#D55E00', '#555555', '#009E73'
fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')
def car(x, y, c, w=3.4, h=1.7): ax.add_patch(Rectangle((x, y-h/2), w, h, fc=c, ec='none'))
# green approach (top) and red approach (bottom), stop line at x=62
for y0, lab, sig in [(28, 'Incoming lane $i$ of the group on green', '#2CA02C'), (12, 'Incoming lane of the group on red', '#D62728')]:
    ax.add_patch(Rectangle((2, y0-2.2), 60, 4.4, fc='#DDE2E8', ec='none')); ax.plot([62, 62], [y0-2.6, y0+2.6], c='k', lw=1.4)
    ax.add_patch(Rectangle((62.6, y0+1.0), 1.6, 1.6, fc=sig, ec='none')); ax.text(3, y0+3.6, lab, fontsize=7.2, fontweight='bold')
    ax.add_patch(Rectangle((64.5, y0-2.2), 16, 4.4, fc='#EEF1F4', ec='none')); ax.text(72.5, y0+3.6, 'outgoing lane $o$', fontsize=6.6, ha='center')
# D zone on the green lane
ax.add_patch(Rectangle((42, 25.8), 20, 4.4, fc=TE, alpha=0.18, ec=TE, lw=0.8, ls='--'))
ax.annotate('', xy=(42, 22.6), xytext=(62, 22.6), arrowprops=dict(arrowstyle='<->', lw=0.7)); ax.text(52, 19.6, '$D$ = 40 m', ha='center', fontsize=6.6)
for x in (44.5, 50.5, 56.5): car(x, 28, TE); ax.annotate('', xy=(x+4.6, 28), xytext=(x+3.5, 28), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=TE))
for x in (8, 18, 30): car(x, 28, '#9AA7B4'); ax.annotate('', xy=(x+4.6, 28), xytext=(x+3.5, 28), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#9AA7B4'))
for x in (67, 73): car(x, 28, '#BBBBBB')
for x in (58, 54, 50, 46, 42): car(x, 12, OR)
car(70, 12, '#BBBBBB')
ax.text(52, 32.8, '$a_i$: moving faster than 3 m/s within $D$, weight $w$\n(a cut of the green would force them to stop)', ha='center', fontsize=6.4, color=TE, linespacing=1.0)
ax.text(20, 24.2, 'further away: counted once in $n_i$', ha='center', fontsize=6.2, color='#555555')
ax.text(50, 7.2, 'queued vehicles: counted in $n_i$', ha='center', fontsize=6.2, color=OR)
# formulas box
ax.add_patch(FancyBboxPatch((81.5, 6), 18.3, 28, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec='#888888', lw=0.8))
ax.text(90.65, 30.8, 'Pressure', ha='center', fontsize=7.4, fontweight='bold')
ax.text(90.65, 25.5, '$P_{green}=\\Sigma[n_i+(w-1)a_i-n_o]$', ha='center', fontsize=5.9, color=TE)
ax.text(90.65, 20.0, '$P_{red}=\\Sigma[n_i-n_o]$', ha='center', fontsize=6.4, color=OR)
ax.text(90.65, 13.5, 'end the green\nif $P_{red}>P_{green}$\nor 60 s reached', ha='center', fontsize=6.4, linespacing=1.1)
ax.text(90.65, 8.0, '$w=1$: Max-Pressure', ha='center', fontsize=6.0, style='italic', color='#444444')
fig.savefig('figures/xai_fig_samp_schematic.png', dpi=300, bbox_inches='tight', pad_inches=0.04); fig.savefig('figures/xai_fig_samp_schematic.pdf', bbox_inches='tight', pad_inches=0.04)
