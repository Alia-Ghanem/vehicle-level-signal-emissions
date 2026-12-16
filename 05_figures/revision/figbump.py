
import matplotlib.text as _mt
def _bump(fig, k=float(__import__('os').environ.get('FIG_K', '1.0')), mn=float(__import__('os').environ.get('FIG_MIN', '0'))):
    if getattr(fig, '_bumped', False): return
    for t in fig.findobj(_mt.Text):
        try: t.set_fontsize(max(t.get_fontsize()*k, mn))
        except Exception: pass
    fig._bumped = True
