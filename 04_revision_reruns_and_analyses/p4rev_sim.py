"""Paper 4 revision reruns (Scientific Reports, 2026-12). Re-uses the original controller code unchanged:
notebooks_v3 (actuated reference, Max-Pressure), paper4_xai/new_controller (SAMP, Advanced-MP).
NOx is not available here (MOVESTAR rates not on disk): only CO2 (NeuralMOVES) and the trip measures are reported."""
import os, sys
from pathlib import Path
WD = Path(os.environ.get('CS_WORKDIR', '.')); CACHE = WD / '.cache'
os.environ.setdefault('SIND_RAW_DIR', str(CACHE / 'sind_raw'))
os.environ.setdefault('DT_V2_OUT_DIR', str(CACHE / 'out'))
os.environ.setdefault('DT_PROJECT_DIR', str(CACHE / 'proj'))
os.environ.setdefault('MOVESTAR_DIR', str(CACHE / 'movestar_placeholder'))
for p_ in ['/mnt/project-files/thesis/paper4_xai/new_controller', '/mnt/project-files/thesis/notebooks_v2', '/mnt/project-files/thesis/notebooks_v3']:
    if p_ not in sys.path: sys.path.insert(0, p_)
import numpy as np, pandas as pd
import twin_rollout_realistic_v3 as RR
import twin_maxpressure_v3 as MPV
import samp_run as SR
import advmp_run as AR
RO = RR.RO; M = RO.M; S = RO.S

def prep(sid, scale=1.0):
    p = M.prep(sid)
    if scale != 1.0:
        ts = M.trk[M.trk.sid == sid]
        p['veh'] = S.replay_vehicles(ts, p['geom'], scale=scale, seed=0)
    return p

def actuated(sid, p, seed):
    city = sid.split('/')[0]; wd = S.temp_dir('dtact_')
    try:
        tll = S.actuated_program(p['links'], p['grp'], min_g=S.ped_min_green(p['geom'], p['grp']))
        k = S.vehicle_kpis(S.run(p['net'], p['veh'], M.PAR[city], tll, p['T'], wd, seed=seed), p['veh'], M.RATES)
    finally:
        S.clean(wd)
    k['seed'] = seed; k['sid'] = sid; k['city'] = city; k['plan'] = 'actuated'
    return k, pd.DataFrame()

def job(ctrl, sid, seed, scale=1.0, w=3.0, D=40.0, slot=10.0):
    M.NET_DIR = Path(f'/tmp/p4rev_net_p{os.getpid()}')
    p = prep(sid, scale)
    if ctrl == 'actuated': k, d = actuated(sid, p, seed)
    elif ctrl == 'mp': k, d = MPV.closed_loop_mp(sid, p, seed, slot, 'count')
    elif ctrl == 'samp':
        SR.SLOT = slot; k, d = SR.closed_loop(sid, p, seed, w, D)
    elif ctrl == 'advmp':
        AR.SLOT = slot; k, d = AR.closed_loop(sid, p, seed, w, 0.0)
    else: raise ValueError(ctrl)
    k['ctrl'] = ctrl; k['scale'] = scale; k['w'] = w; k['D'] = D; k['slot'] = slot; k['nox_g'] = np.nan
    if len(d): d['ctrl'] = ctrl; d['scale'] = scale; d['w'] = w; d['D'] = D; d['slot'] = slot
    return k, d
