# Code cells of the analysis notebook used for the revision analyses (outputs removed).
# Cells ran in order in one Python kernel; inputs are the simulation outputs and the files in derived_tables/.

# %% cell 1
import pandas as pd, numpy as np, json, os
from pathlib import Path
T = Path('host/mnt/attach/project-files/thesis'); P4 = T/'paper4_xai'
for f in ['xai_compare_pairs.parquet','xai_vehicle_pairs.parquet']:
    d = pd.read_parquet(P4/f); print(f, d.shape); print(d.columns.tolist())
    for c in ['ctrl','plan','seed']:
        if c in d: print(c, d[c].value_counts().to_dict())
cp = pd.read_parquet(P4/'xai_compare_pairs.parquet'); print(cp.head(3).T)

# %% cell 2
import pandas as pd, numpy as np, json, os
from pathlib import Path
T = Path('/mnt/project-files/thesis'); P4 = T/'paper4_xai'; PROC = T/'v3_outputs/processed'; TAB = T/'v3_outputs/tables'
os.makedirs('.cache', exist_ok=True)
cols = ['sid','city','vid','seed','depart','arrival','duration','co2_g','nox_g','timeLoss','stopped_s','waitingCount','mean_speed','km','arm_in','arm_out','cls','block']
A = pd.read_csv(PROC/'06C_v3_twin_mpc_vehicles.csv.gz', usecols=cols+['plan']); A = A[A.plan=='actuated'].drop(columns='plan')
held = pd.read_csv(PROC/'06C_v3f_realistic_heldout_T1_vehicles.csv.gz', usecols=['sid']).sid.unique(); A = A[A.sid.isin(held)].reset_index(drop=True)
print('actuated', A.shape, A.seed.value_counts().to_dict(), A.sid.nunique())
FILES = {'Max-Pressure': PROC/'06C_v3g_maxpressure_heldout_vehicles.csv.gz', 'Advanced-MP': P4/'new_controller/advmp_heldout_vehicles.csv.gz', 'SAMP': P4/'new_controller/samp_heldout_vehicles.csv.gz',
         'PPO-local-275k': PROC/'06C_v3g_rl_local_heldout_vehicles.csv.gz', 'PPO-LA-275k': PROC/'06C_v3g_rl_info_heldout_vehicles.csv.gz', 'PPO-LA-800k': PROC/'06C_v3l_rl_long_heldout_vehicles.csv.gz'}
V = {}
for k,f in FILES.items():
    d = pd.read_csv(f); print(k, d.shape, sorted(d.seed.unique()), d.plan.unique()[:5] if 'plan' in d else '', d.sid.nunique())
    V[k] = d[[c for c in cols if c in d]]
print(A.describe().T[['min','max','mean']])
print('arrival<0 in actuated:', (A.arrival<0).sum(), 'nan arrival', A.arrival.isna().sum())
aud = pd.read_csv(T/'v2_outputs/tables/01_v2_scene_audit.csv'); print(aud.columns.tolist()[:40])
print(A.cls.value_counts())

# %% cell 3
keys = pd.read_csv(TAB/'06C_v3_twin_mpc_choices.csv'); keys = keys[keys.variant=='ml'][['sid','block']].drop_duplicates()
A['stop'] = (A.stopped_s>0).astype(float)
base = {s: A[A.seed!=s].groupby(['sid','vid']).agg(b_stop=('stop','mean'), b_stopped_s=('stopped_s','mean'), b_timeloss=('timeLoss','mean'), b_speed=('mean_speed','mean')) for s in [0,1,2]}
mcols = ['co2_g','nox_g','timeLoss','stopped_s','waitingCount','duration','arrival']
out = []
for name, d0 in V.items():
    for s in [0,1,2]:
        v = d0[d0.seed==s].merge(keys, on=['sid','block']); a = A[A.seed==s]
        m = v.merge(a[['sid','vid']+mcols], on=['sid','vid'], suffixes=('','_a')); assert len(m)==len(v)
        m = m.join(base[s], on=['sid','vid']); m['ctrl']=name; m['cell_seed']=s
        out.append(m)
X = pd.concat(out, ignore_index=True); X['day'] = X.sid.str.rsplit('_', n=1).str[0]; X['st'] = X.b_stop>0
for c in mcols[:-1]: X['d_'+c] = X[c]-X[c+'_a']
X.to_parquet('.cache/pairs_extended.parquet')
print(X.groupby('ctrl').size())
# check against paper numbers: net CO2 % and stopper/non-stopper shares
for c,g in X.groupby('ctrl'):
    Tt = g.co2_g_a.sum(); print(c, 'net %.2f stop %.2f non %.2f | NOx net %.2f stop %.2f non %.2f' % (100*g.d_co2_g.sum()/Tt, 100*g.d_co2_g[g.st].sum()/Tt, 100*g.d_co2_g[~g.st].sum()/Tt,
          100*g.d_nox_g.sum()/g.nox_g_a.sum(), 100*g.d_nox_g[g.st].sum()/g.nox_g_a.sum(), 100*g.d_nox_g[~g.st].sum()/g.nox_g_a.sum()))

# %% cell 4
rng = np.random.default_rng(0)
days = np.array(sorted(X.day.unique())); NB = 5000
draws = [rng.choice(days, len(days)) for _ in range(NB)]
def agg_day(g):
    # per day and status sums
    t = g.groupby(['day','st']).agg(n=('vid','size'), co2=('d_co2_g','sum'), co2a=('co2_g_a','sum'), nox=('d_nox_g','sum'), noxa=('nox_g_a','sum'),
            dl=('d_timeLoss','sum'), dla=('timeLoss_a','sum'), sp=('d_stopped_s','sum'), spa=('stopped_s_a','sum'), ns=('d_waitingCount','sum'), nsa=('waitingCount_a','sum'),
            tt=('d_duration','sum'), tta=('duration_a','sum')).unstack('st').fillna(0)
    return t.reindex(days).fillna(0)
def summ(t, idx):
    s = t.loc[idx].sum(); n = s['n'].sum(); r = {}
    for m, b in [('co2','co2a'),('nox','noxa')]:
        Tt = s[b].sum(); r[m+'_net'] = 100*s[m].sum()/Tt; r[m+'_stop'] = 100*s[m][True]/Tt; r[m+'_non'] = 100*s[m][False]/Tt
    for m, b in [('dl','dla'),('sp','spa'),('ns','nsa'),('tt','tta')]:
        r[m+'_all'] = s[m].sum()/n; r[m+'_stop'] = s[m][True]/s['n'][True]; r[m+'_non'] = s[m][False]/s['n'][False]; r[m+'_pct'] = 100*s[m].sum()/s[b].sum()
    return r
TT = {c: agg_day(g) for c,g in X.groupby('ctrl')}
est = {c: summ(t, days) for c,t in TT.items()}
BS = {c: pd.DataFrame([summ(t, ix) for ix in draws]) for c,t in TT.items()}
rows=[]
for c in TT:
    for k,v in est[c].items(): rows.append({'ctrl':c,'metric':k,'est':v,'lo':BS[c][k].quantile(.025),'hi':BS[c][k].quantile(.975)})
for a_,b_ in [('SAMP','Max-Pressure'),('SAMP','Advanced-MP')]:
    for k in est['SAMP']:
        d = BS[a_][k]-BS[b_][k]; rows.append({'ctrl':f'{a_} minus {b_}','metric':k,'est':est[a_][k]-est[b_][k],'lo':d.quantile(.025),'hi':d.quantile(.975)})
R1 = pd.DataFrame(rows); os.makedirs('rev', exist_ok=True); R1.to_csv('rev/decomp_all_metrics.csv', index=False)
pv = R1.assign(s=lambda d: d.apply(lambda r: f"{r.est:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]", axis=1)).pivot(index='metric', columns='ctrl', values='s')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(pv[['Max-Pressure','Advanced-MP','SAMP','SAMP minus Max-Pressure','SAMP minus Advanced-MP']].to_string())
print(pv[['PPO-local-275k','PPO-LA-275k','PPO-LA-800k']].to_string())

# %% cell 5
import os, sys, gzip, shutil, time
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR']); CACHE = WD / '.cache'; T = Path('/mnt/project-files/thesis')
# 1. raw dir: decompressed light files + links to the compressed track files (only the light file is read by prep)
raw = CACHE / 'sind_raw'
for city in ['Changchun', 'Chongqing', 'Tianjin', "Xi'an"]:
    for sc in sorted((T / 'sind_raw_cache' / city).iterdir()):
        if not sc.is_dir(): continue
        d = raw / city / sc.name; d.mkdir(parents=True, exist_ok=True)
        for f in sc.iterdir():
            n = f.name
            if 'TrafficLight' in n and n.endswith('.csv.gz'):
                out = d / n[:-3]
                if not out.exists():
                    with gzip.open(f) as fi, open(out, 'wb') as fo: shutil.copyfileobj(fi, fo)
            elif n.lower().startswith('veh_smoothed_tracks'):
                l = d / n
                if not l.exists(): l.symlink_to(f)
# 2. combined output dir (the original runs had v2 and v3 outputs in one folder)
out = CACHE / 'out'
for sub in ['processed', 'tables']:
    (out / sub).mkdir(parents=True, exist_ok=True)
    for src in [T / 'v2_outputs' / sub, T / 'v3_outputs' / sub]:
        for f in src.iterdir():
            l = out / sub / f.name
            if not l.exists() and not l.is_symlink(): l.symlink_to(f)
# 3. MOVESTAR NOx rates are not on disk: placeholder with zero NOx (reruns report CO2 and delay only; NOx is set to NaN)
ms = CACHE / 'movestar_placeholder' / 'MOVESTAR_Python_v1.4'; ms.mkdir(parents=True, exist_ok=True)
ops = [0, 1, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 27, 28, 29, 30, 33, 35, 36, 37, 38, 39, 40]
for fn in ['EmsRate_1.csv', 'EmsRate_2.csv']:
    (ms / fn).write_text('\n'.join(f'{o},0,0,0,0,0,0,0' for o in ops) + '\n')
print('raw scenes', sum(1 for _ in raw.glob('*/*')), 'tables', len(list((out / 'tables').iterdir())))

# %% cell 6
mod = r'''"""Paper 4 revision reruns (Scientific Reports, 2026-12). Re-uses the original controller code unchanged:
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
'''
from pathlib import Path
import os, sys, time, importlib
(Path('rev/sim')).mkdir(parents=True, exist_ok=True)
Path('rev/sim/p4rev_sim.py').write_text(mod)
sys.path.insert(0, str(Path('rev/sim').resolve()))
t0 = time.time()
import p4rev_sim as P
print('import', round(time.time() - t0, 1), 's; held-out', len(P.RO.HELD), 'calibration', len(P.RO.CAL))
import pandas as pd
sid = P.RO.HELD[0]; PROC = Path('/mnt/project-files/thesis/v3_outputs/processed'); NC = Path('/mnt/project-files/thesis/paper4_xai/new_controller')
A = pd.read_csv(PROC / '06C_v3_twin_mpc_vehicles.csv.gz'); A = A[(A.plan == 'actuated') & (A.sid == sid) & (A.seed == 0)]
for ctrl, ref in [('actuated', A)]:
    t0 = time.time(); k, d = P.job(ctrl, sid, 0)
    m = k.merge(ref[['vid', 'co2_g', 'timeLoss']].assign(vid=lambda x: x.vid.astype(str)), on='vid', suffixes=('', '_ref'))
    print(ctrl, sid, 'time', round(time.time() - t0, 1), 's  veh', len(k), len(ref), 'matched', len(m),
          'CO2 sum', round(k.co2_g.sum(), 2), 'ref', round(ref.co2_g.sum(), 2), 'max|dCO2|', round((m.co2_g - m.co2_g_ref).abs().max(), 4),
          'max|dDelay|', round((m.timeLoss - m.timeLoss_ref).abs().max(), 4))

# %% cell 7
import pandas as pd, time, sys
# the forecast table only feeds the forecast-based Webster plans (not used by any controller rerun here)
pd.DataFrame(columns=['target', 'model_fs', 'repeat', 'horizon_s', 'w', 'sid', 'arm', 'yhat']).to_csv(CACHE / 'out/processed/02K_v2_predictions.csv.gz', index=False)
for m_ in [k for k in list(sys.modules) if k.startswith(('p4rev_sim', 'twin_', 'samp_run', 'advmp_run', 'dtv'))]: del sys.modules[m_]
t0 = time.time(); import p4rev_sim as P
print('import', round(time.time() - t0, 1), 's; held-out', len(P.RO.HELD), 'calibration', len(P.RO.CAL))
sid = P.RO.HELD[0]; PROC = Path('/mnt/project-files/thesis/v3_outputs/processed'); NC = Path('/mnt/project-files/thesis/paper4_xai/new_controller')
A = pd.read_csv(PROC / '06C_v3_twin_mpc_vehicles.csv.gz'); A = A[(A.plan == 'actuated') & (A.sid == sid) & (A.seed == 0)]
MPr = pd.read_csv(PROC / '06C_v3g_maxpressure_heldout_vehicles.csv.gz'); MPr = MPr[(MPr.sid == sid) & (MPr.seed == 0)]
SAr = pd.read_csv(NC / 'samp_heldout_vehicles.csv.gz'); SAr = SAr[(SAr.sid == sid) & (SAr.seed == 0)]
chk = {}
for ctrl, ref in [('actuated', A), ('mp', MPr), ('samp', SAr)]:
    t0 = time.time(); k, d = P.job(ctrl, sid, 0)
    m = k.assign(vid=k.vid.astype(str)).merge(ref[['vid', 'co2_g', 'timeLoss']].assign(vid=lambda x: x.vid.astype(str)), on='vid', suffixes=('', '_ref'))
    chk[ctrl] = round(time.time() - t0, 1)
    print(ctrl, sid, 'time', chk[ctrl], 's  veh', len(k), len(ref), 'matched', len(m),
          'CO2 sum', round(k.co2_g.sum(), 2), 'ref', round(ref.co2_g.sum(), 2), 'max|dCO2|', round((m.co2_g - m.co2_g_ref).abs().max(), 4),
          'max|dDelay|', round((m.timeLoss - m.timeLoss_ref).abs().max(), 4))

# %% cell 8
import subprocess, importlib.metadata as im
print('sumo', im.version('eclipse-sumo'), subprocess.run([P.S.SUMO_BIN, '--version'], capture_output=True, text=True).stdout.splitlines()[0])
aud_s = set(P.M.aud.index); sc = set(P.M.scenes)
print('audit', len(aud_s), 'scenes found', len(sc), 'with light', sum(1 for s in sc if P.M.scenes[s].light is not None))
print('audit not in scenes', sorted(aud_s - sc)[:40])
print('scenes not in audit', sorted(sc - aud_s)[:10])
H = pd.read_csv(NC / 'samp_heldout_vehicles.csv.gz', usecols=['sid']).sid.unique(); print('stored held-out', len(H), sorted(set(H) - set(P.RO.HELD))[:40])

# %% cell 9
for city in ['Changchun', 'Chongqing', 'Tianjin', "Xi'an"]:
    for sc in sorted((T / 'sind_raw_cache' / city).iterdir()):
        if not sc.is_dir(): continue
        d = raw / city / sc.name; d.mkdir(parents=True, exist_ok=True)
        for f in sc.iterdir():
            n = f.name.lower()
            if 'traffic' in n and 'light' in n and n.endswith('.csv.gz'):
                o = d / f.name[:-3]
                if not o.exists():
                    with gzip.open(f) as fi, open(o, 'wb') as fo: shutil.copyfileobj(fi, fo)
        if not any(x.name.lower().startswith('veh_smoothed_tracks') for x in d.iterdir()):
            (d / 'Veh_smoothed_tracks.csv').write_text('')   # placeholder: tracks come from 01_v2_tracks
for m_ in [k for k in list(sys.modules) if k.startswith(('p4rev_sim', 'twin_', 'samp_run', 'advmp_run', 'dtv'))]: del sys.modules[m_]
import p4rev_sim as P
print('held-out', len(P.RO.HELD), 'calibration', len(P.RO.CAL), 'missing vs stored', sorted(set(H) - set(P.RO.HELD)))

# %% cell 10
runner = r'''"""Batch reruns for the Paper 4 revision. One file per configuration in rev/sim/out; finished configurations are skipped.
Order: (1) ten seeds of the four controllers at observed demand, (2) SAMP ablations post hoc (seeds 0-2), (3) demand 0.8 / 1.2 (seeds 0-2)."""
import os, sys, time, json
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR']); sys.path.insert(0, str(WD / 'rev/sim'))
import pandas as pd
from joblib import Parallel, delayed
import p4rev_sim as P
OUT = WD / 'rev/sim/out'; OUT.mkdir(parents=True, exist_ok=True)
HELD = P.RO.HELD
CONFIGS = []
for sd in range(10):
    for c in ['actuated', 'mp', 'advmp', 'samp']:
        CONFIGS.append((f'{c}_s{sd}', [(c, s, sd, 1.0, 3.0, 40.0, 10.0) for s in HELD]))
ABL = [('samp_w2_d40', 2.0, 40.0, 10.0), ('samp_w4_d40', 4.0, 40.0, 10.0), ('samp_w3_d20', 3.0, 20.0, 10.0), ('samp_w3_d80', 3.0, 80.0, 10.0),
       ('samp_w3_dinf', 3.0, 1000.0, 10.0), ('samp_w3_d40_slot5', 3.0, 40.0, 5.0)]
for name, w, D, sl in ABL:
    CONFIGS.append((name, [('samp', s, sd, 1.0, w, D, sl) for s in HELD for sd in (0, 1, 2)]))
CONFIGS.append(('mp_slot5', [('mp', s, sd, 1.0, 3.0, 40.0, 5.0) for s in HELD for sd in (0, 1, 2)]))
for sc in (0.8, 1.2):
    for c in ['actuated', 'mp', 'advmp', 'samp']:
        CONFIGS.append((f'{c}_scale{sc:g}', [(c, s, sd, sc, 3.0, 40.0, 10.0) for s in HELD for sd in (0, 1, 2)]))
only = sys.argv[1:] if len(sys.argv) > 1 else None
log = OUT / 'progress.log'
for name, jobs in CONFIGS:
    if only and not any(name.startswith(o) for o in only): continue
    f = OUT / f'{name}_vehicles.csv.gz'
    if f.exists(): continue
    t0 = time.time()
    res = Parallel(n_jobs=4)(delayed(P.job)(*j) for j in jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(f, index=False)
    dd = [r[1] for r in res if len(r[1])]
    if dd: pd.concat(dd, ignore_index=True).to_csv(OUT / f'{name}_decisions.csv.gz', index=False)
    with open(log, 'a') as fh: fh.write(f'{time.strftime("%H:%M:%S")} {name} {len(jobs)} runs {time.time()-t0:.0f}s\n')
print('done')
'''
Path('rev/sim/p4rev_batch.py').write_text(runner); print('written')

# %% cell 11
import runpy, sys
sys.argv = ['p4rev_batch.py']
runpy.run_path('rev/sim/p4rev_batch.py', run_name='__main__')

# %% cell 12
from pathlib import Path
import runpy, sys
src = Path('rev/sim/p4rev_batch.py').read_text()
src = src.replace('from joblib import Parallel, delayed\n', 'import multiprocessing as mp\ndef _run(j):\n    return P.job(*j)\n')
src = src.replace('    res = Parallel(n_jobs=4)(delayed(P.job)(*j) for j in jobs)\n',
                  '    with mp.get_context("fork").Pool(4, maxtasksperchild=25) as pool:\n        res = pool.map(_run, jobs, chunksize=1)\n')
Path('rev/sim/p4rev_batch.py').write_text(src)
sys.argv = ['p4rev_batch.py']
runpy.run_path('rev/sim/p4rev_batch.py', run_name='__main__')

# %% cell 13
import numpy as np, pandas as pd, json
from pathlib import Path
if 'X' not in globals() or 'ctrl' not in X.columns:
    X = pd.read_parquet('.cache/pairs_extended.parquet')
print(X.shape, sorted(X.ctrl.unique())); print(list(X.columns))

# %% cell 14
T_ = Path('/mnt/project-files/thesis')
aud = pd.read_csv(T_ / 'v2_outputs/tables/01_v2_scene_audit.csv'); aud['sid'] = aud.city + '/' + aud.scene; DUR = aud.set_index('sid').duration_s
days = np.array(sorted(X.day.unique())); rng = np.random.default_rng(1)
DRAW = [rng.choice(days, len(days)) for _ in range(2000)]
CTRL = ['Max-Pressure', 'Advanced-MP', 'SAMP', 'PPO-local-275k', 'PPO-LA-275k', 'PPO-LA-800k']
def dec(d, st):
    a, x = d.co2_g_a.to_numpy(), d.d_co2_g.to_numpy(); s = st.to_numpy()
    return np.array([100 * x.sum() / a.sum(), 100 * x[s].sum() / a[s].sum(), 100 * x[~s].sum() / a[~s].sum(), -x[s].sum() / x[~s].sum(), 100 * s.mean()])
def boot_dec(d, st, B=DRAW):
    est = dec(d, st); g = {k: v.index.to_numpy() for k, v in d.groupby('day')}
    bs = []
    for dr in B:
        idx = np.concatenate([g[k] for k in dr]); bs.append(dec(d.loc[idx], st.loc[idx]))
    bs = np.array(bs); return est, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
# A. status definitions
rows = []
for c in ['Max-Pressure', 'Advanced-MP', 'SAMP', 'PPO-LA-800k']:
    d = X[X.ctrl == c].reset_index(drop=True)
    defs = {'paper: stopped in >=1 of the 2 other actuated seeds': d.b_stop > 0,
            'stopped in both other actuated seeds': d.b_stop >= 0.999,
            'mean stopped time in other seeds >= 5 s': d.b_stopped_s >= 5,
            'mean stopped time in other seeds >= 10 s': d.b_stopped_s >= 10,
            'same-seed actuated run (circular, contrast only)': d.waitingCount_a > 0}
    for k, st in defs.items():
        e, lo, hi = boot_dec(d, st, DRAW[:1000])
        rows.append(dict(ctrl=c, status=k, share_stoppers=e[4], net=e[0], net_lo=lo[0], net_hi=hi[0], stop=e[1], stop_lo=lo[1], stop_hi=hi[1],
                         non=e[2], non_lo=lo[2], non_hi=hi[2], ratio=e[3], ratio_lo=lo[3], ratio_hi=hi[3]))
SD = pd.DataFrame(rows); SD.to_csv('rev/status_definition_sensitivity.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(SD[['ctrl', 'status', 'share_stoppers', 'net', 'stop', 'non', 'ratio', 'ratio_lo', 'ratio_hi']].round(2).to_string(index=False))
# B. per seed and leave-one-seed-out
rows = []
for c in CTRL:
    d = X[X.ctrl == c]
    for s in [0, 1, 2]:
        e = dec(d[d.cell_seed == s], d[d.cell_seed == s].st); rows.append(dict(ctrl=c, seeds=f'seed {s}', net=e[0], stop=e[1], non=e[2], ratio=e[3]))
    for s in [0, 1, 2]:
        dd = d[d.cell_seed != s]; e = dec(dd, dd.st); rows.append(dict(ctrl=c, seeds=f'without seed {s}', net=e[0], stop=e[1], non=e[2], ratio=e[3]))
PS = pd.DataFrame(rows); PS.to_csv('rev/per_seed_decomposition.csv', index=False)
print(PS.pivot_table(index='ctrl', columns='seeds', values='net').round(2).to_string())
print(PS.pivot_table(index='ctrl', columns='seeds', values='ratio').round(2).to_string())

# %% cell 15
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
_helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-lit-review/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
_helper = pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found")
LITREV_DIR = str(_helper.parent)
exec(_helper.read_text())
Q = {
 'zhang2023cac': 'Zhang Zhang Liu Chen 2023 Towards Sustainable Urban Intersections: An Equitable Vehicle Emission-Based Traffic Signal Control System China Automation Congress',
 'cederle2025': 'Cederle 2025 A Fairness-Oriented Multi-Objective Reinforcement Learning Approach for Autonomous Intersection Management IFAC-PapersOnLine',
 'zhang2024mmd': 'Zhang Zhou Wang Song 2024 MMD-TSC adaptive multi-objective traffic signal control energy saving traffic efficiency Energies',
 'guler2019': 'Guler 2019 equity traffic signal control connected vehicle isolated intersection',
 'liang2020': 'Liang Guler Gayah 2020 An equitable traffic signal control scheme at isolated signalized intersections using Connected Vehicle technology',
 'christofa2013': 'Christofa Papamichail Skabardonis 2013 person-based traffic responsive signal control optimization',
 'varaiya2013': 'Varaiya 2013 Max pressure control of a network of signalized intersections',
 'wei2019presslight': 'Wei 2019 PressLight learning max pressure control to coordinate traffic signals',
 'zhang2022advmp': 'Zhang 2022 Expression might be enough representing pressure and demand for reinforcement learning based traffic signal control ICML',
 'chen2020mplight': 'Chen 2020 Toward a thousand lights decentralized deep reinforcement learning large-scale traffic signal control AAAI',
 'karagulian2019': 'Karagulian 2019 pedestrian exposure traffic lights intersections air pollution',
 'goel2016': 'Goel Kumar 2016 characterisation of nanoparticle emissions and exposure at traffic intersections',
 'fujii2018': 'Fujii 2018 exposure to air pollutants signalized intersection queue waiting',
 'wolf2020': 'Wolf 2020 Max-pressure fairness traffic signal',
 'raeis2023': 'Raeis Leon-Garcia 2021 A deep reinforcement learning approach for fair traffic signal control',
 'ault2021': 'Ault Sharon 2021 Reinforcement learning benchmarks for traffic signal control RESCO',
 'grieves2022digitaltwin': 'Kritzinger 2018 Digital Twin in manufacturing a categorical literature review and classification',
 'wu2020digitaltwin_transport': 'digital twin intelligent transportation systems review 2023 IEEE',
 'noaeen2022': 'Noaeen 2022 Reinforcement learning in urban network traffic signal control a systematic literature review',
 'lu2023dt': 'Wang 2022 Digital twin for intelligent transportation systems survey mobility',
}
res = {k: crossref_lookup(v) for k, v in Q.items()}
for k, r in res.items():
    print(k, '|', None if r is None else (r['doi'], r['year'], r['title'][:110], r['authors'][:60] if r.get('authors') else ''))

# %% cell 16
dix = {d: i for i, d in enumerate(days)}
CNT = np.zeros((2000, len(days)))
for b, dr in enumerate(DRAW):
    for d_ in dr: CNT[b, dix[d_]] += 1
def dayagg(d, cols):
    g = d.groupby('day')[cols].sum().reindex(days).fillna(0).to_numpy(); return g
def ci(est_fn, G):
    est = est_fn(G.sum(0)); bs = np.array([est_fn(c @ G) for c in CNT]); return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
def contrib(d, st):
    d = d.assign(a=d.co2_g_a, xs=np.where(st, d.d_co2_g, 0.0), xn=np.where(~st, d.d_co2_g, 0.0), ns=st.astype(float), one=1.0)
    G = dayagg(d, ['a', 'xs', 'xn', 'ns', 'one']); out = {}
    for k, f in {'G_stop': lambda s: 100 * s[1] / s[0], 'C_non': lambda s: 100 * s[2] / s[0], 'net': lambda s: 100 * (s[1] + s[2]) / s[0],
                 'ratio': lambda s: -s[1] / s[2], 'share_stop': lambda s: 100 * s[3] / s[4]}.items():
        out[k] = ci(f, G)
    return out
rows = []
for c in ['Max-Pressure', 'Advanced-MP', 'SAMP', 'PPO-LA-800k']:
    d = X[X.ctrl == c].reset_index(drop=True)
    defs = {'A (paper): stopped in at least one of the two other actuated seeds': d.b_stop > 0,
            'B: stopped in both other actuated seeds': d.b_stop >= 0.999,
            'C: mean stopped time in the other seeds >= 5 s': d.b_stopped_s >= 5,
            'D: mean stopped time in the other seeds >= 10 s': d.b_stopped_s >= 10,
            'E: same-seed actuated run (circular; contrast only)': d.waitingCount_a > 0}
    for k, st in defs.items():
        o = contrib(d, st); r = dict(ctrl=c, status=k)
        for m, (e, lo, hi) in o.items(): r[m] = e; r[m + '_lo'] = lo; r[m + '_hi'] = hi
        rows.append(r)
SD = pd.DataFrame(rows); SD.to_csv('rev/status_definition_sensitivity.csv', index=False)
f2 = lambda r, m: f"{r[m]:+.2f} [{r[m+'_lo']:+.2f}, {r[m+'_hi']:+.2f}]"
for _, r in SD.iterrows(): print(f"{r.ctrl:13s} {r.status[:58]:58s} share {r.share_stop:5.1f}  G {f2(r,'G_stop')}  C {f2(r,'C_non')}  ratio {r.ratio:.2f} [{r.ratio_lo:.2f},{r.ratio_hi:.2f}]")
# per-seed decomposition as contributions
rows = []
for c in CTRL:
    d = X[X.ctrl == c]
    for lab, dd in [(f'seed {s}', d[d.cell_seed == s]) for s in (0, 1, 2)] + [(f'without seed {s}', d[d.cell_seed != s]) for s in (0, 1, 2)] + [('all', d)]:
        a = dd.co2_g_a.sum(); xs = dd.d_co2_g[dd.st].sum(); xn = dd.d_co2_g[~dd.st].sum()
        rows.append(dict(ctrl=c, seeds=lab, net=100 * (xs + xn) / a, G_stop=100 * xs / a, C_non=100 * xn / a, ratio=-xs / xn,
                         delay_s=dd.d_timeLoss.mean(), stopped_s=dd.d_stopped_s.mean()))
PS = pd.DataFrame(rows); PS.to_csv('rev/per_seed_decomposition.csv', index=False)
print(PS.pivot_table(index='ctrl', columns='seeds', values='G_stop').round(2).to_string())
print(PS.pivot_table(index='ctrl', columns='seeds', values='C_non').round(2).to_string())

# %% cell 17
MAIN = ['Max-Pressure', 'Advanced-MP', 'SAMP', 'PPO-local-275k', 'PPO-LA-275k', 'PPO-LA-800k']
# C. occupancy-weighted (person-level) delay and stopped time; scenarios: low / central / high
OCC = {'low': {'car': 1.1, 'bus': 10.0, 'truck': 1.0}, 'central': {'car': 1.3, 'bus': 20.0, 'truck': 1.0}, 'high': {'car': 1.6, 'bus': 50.0, 'truck': 1.0}}
rows = []
for c in MAIN:
    d = X[X.ctrl == c]
    r = dict(ctrl=c, veh_delay=d.d_timeLoss.mean(), bus_cells=int((d.cls == 'bus').sum()), bus_delay=d.d_timeLoss[d.cls == 'bus'].mean(),
             bus_stop_share=100 * d.st[d.cls == 'bus'].mean(), car_delay=d.d_timeLoss[d.cls == 'car'].mean())
    for k, o in OCC.items():
        w = d.cls.map(o).to_numpy(); dl = d.d_timeLoss.to_numpy(); s = d.st.to_numpy()
        r[f'person_delay_{k}'] = (w * dl).sum() / w.sum()
        r[f'person_delay_stop_{k}'] = (w[s] * dl[s]).sum() / w[s].sum(); r[f'person_delay_non_{k}'] = (w[~s] * dl[~s]).sum() / w[~s].sum()
        r[f'bus_share_persons_{k}'] = 100 * w[d.cls.to_numpy() == 'bus'].sum() / w.sum()
        r[f'person_hours_change_per_h_{k}'] = (w * dl).sum() / 3600
    rows.append(r)
OC = pd.DataFrame(rows); OC.to_csv('rev/occupancy_weighted.csv', index=False)
print(OC[['ctrl', 'veh_delay', 'person_delay_low', 'person_delay_central', 'person_delay_high', 'bus_cells', 'bus_delay', 'bus_stop_share', 'bus_share_persons_central']].round(2).to_string(index=False))
print(OC[['ctrl', 'person_delay_stop_central', 'person_delay_non_central']].round(2).to_string(index=False))
# D. congestion strata (recording-level actuated mean delay over the 3 actuated seeds, terciles)
A3 = X[X.ctrl == 'Max-Pressure'].groupby('sid').timeLoss_a.mean()
cong = pd.qcut(A3, 3, labels=['low', 'medium', 'high']); print('tercile cut points (s):', A3.quantile([1/3, 2/3]).round(1).to_dict())
rows = []
for c in MAIN:
    d = X[X.ctrl == c].assign(cg=lambda z: z.sid.map(cong))
    for g, dd in d.groupby('cg', observed=True):
        rec = dd.groupby('sid').apply(lambda z: pd.Series(dict(co2=100 * z.d_co2_g.sum() / z.co2_g_a.sum(), dl=z.d_timeLoss.mean())), include_groups=False)
        e = contrib(dd.reset_index(drop=True), dd.reset_index(drop=True).st)
        rows.append(dict(ctrl=c, congestion=g, n_rec=dd.sid.nunique(), act_delay=dd.timeLoss_a.mean(), net=e['net'][0], net_lo=e['net'][1], net_hi=e['net'][2],
                         G_stop=e['G_stop'][0], C_non=e['C_non'][0], ratio=e['ratio'][0], delay_change_s=dd.d_timeLoss.mean(),
                         rec_better=int((rec.co2 < 0).sum())))
CG = pd.DataFrame(rows); CG.to_csv('rev/congestion_strata.csv', index=False)
print(CG.round(2).to_string(index=False))

# %% cell 18
from scipy import stats
rows, apr = [], []
for c in MAIN:
    d = X[X.ctrl == c].copy()
    nb = d.groupby('sid').block.nunique() * 300.0      # length of the decision blocks (same vehicle set for controller and actuated)
    d['win'] = d.sid.map(nb); d['T'] = d.sid.map(DUR)
    # mean queue per approach (vehicles stopped), Little's law: total stopped vehicle-seconds / window, per seed cell
    q = d.groupby(['sid', 'cell_seed', 'arm_in']).agg(qa=('stopped_s_a', 'sum'), qc=('stopped_s', 'sum'), win=('win', 'first'))
    q['qa'] /= q.win; q['qc'] /= q.win
    qa = q.groupby(['sid', 'arm_in'])[['qa', 'qc']].mean()
    # throughput: vehicles that have left the junction by the end of the recording (T), per hour of recording
    thr_a = (d.arrival_a <= d['T']).groupby([d.sid, d.cell_seed]).sum(); thr_c = (d.arrival <= d['T']).groupby([d.sid, d.cell_seed]).sum()
    resid_a = ((d.depart <= d['T']) & (d.arrival_a > d['T'])).groupby([d.sid, d.cell_seed]).sum(); resid_c = ((d.depart <= d['T']) & (d.arrival > d['T'])).groupby([d.sid, d.cell_seed]).sum()
    hrs = d.groupby(['sid', 'cell_seed'])['T'].first() / 3600
    # approach-level delay change (vehicle-level t statistic within approach, seeds pooled)
    for (sid, arm), z in d.groupby(['sid', 'arm_in']):
        t_ = stats.ttest_1samp(z.d_timeLoss, 0).statistic if len(z) > 2 and z.d_timeLoss.std() > 0 else np.nan
        apr.append(dict(ctrl=c, sid=sid, city=sid.split('/')[0], arm=arm, n=len(z), delay_a=z.timeLoss_a.mean(), d_delay=z.d_timeLoss.mean(), t=t_,
                        q_a=qa.loc[(sid, arm), 'qa'], q_c=qa.loc[(sid, arm), 'qc'], d_co2_pct=100 * z.d_co2_g.sum() / z.co2_g_a.sum()))
    rows.append(dict(ctrl=c, mean_queue_act=qa.qa.mean(), mean_queue_ctrl=qa.qc.mean(), queue_change_pct=100 * (qa.qc.sum() / qa.qa.sum() - 1),
                     share_approaches_queue_up10=100 * ((qa.qc / qa.qa.clip(lower=1e-9) - 1) > 0.10).mean(),
                     max_approach_queue_act=qa.qa.max(), max_approach_queue_ctrl=qa.qc.max(),
                     throughput_act_vph=(thr_a / hrs).mean(), throughput_ctrl_vph=(thr_c / hrs).mean(), throughput_change_pct=100 * (thr_c.sum() / thr_a.sum() - 1),
                     residual_at_T_act=resid_a.mean(), residual_at_T_ctrl=resid_c.mean(),
                     delay_act_s=d.timeLoss_a.mean(), delay_ctrl_s=d.timeLoss.mean(), stops_act=d.waitingCount_a.mean(), stops_ctrl=d.waitingCount.mean()))
OPS = pd.DataFrame(rows); OPS.to_csv('rev/operational_kpis.csv', index=False)
print(OPS.round(3).to_string(index=False))
APR = pd.DataFrame(apr); APR.to_csv('rev/approach_level_delay_queue.csv', index=False)
summ_a = APR.groupby('ctrl').apply(lambda z: pd.Series(dict(n_app=len(z), q10=z.d_delay.quantile(.1), med=z.d_delay.median(), q90=z.d_delay.quantile(.9),
          sig_worse=int((z.t > 1.96).sum()), sig_better=int((z.t < -1.96).sum()), worse_gt5s=int((z.d_delay > 5).sum()))), include_groups=False)
print(summ_a.round(2).to_string())

# %% cell 19
P4 = T_ / 'paper4_xai'
AL = pd.read_csv(P4 / 'xai_approach_level.csv'); AL['city'] = AL.sid.str.split('/').str[0]
print('approaches', len(AL), 'n>=30:', (AL.n >= 30).sum(), 'recordings', AL[AL.n >= 30].sid.nunique(), 'n range', AL.n.min(), AL.n.max())
A30 = AL[AL.n >= 30]
def tab6(z):
    return pd.Series(dict(recordings=z.sid.nunique(), approaches=len(z), vehicles_median=z.n.median(), q10=z.pct.quantile(.1), median=z.pct.median(), q90=z.pct.quantile(.9),
                          share_lower=100 * (z.pct < 0).mean(), clearly_lower=100 * (z.t < -1.96).mean(), clearly_higher=100 * (z.t > 1.96).mean(), t_min=z.t.min(), t_max=z.t.max()))
T6 = pd.concat([A30.groupby('city').apply(tab6, include_groups=False), tab6(A30).to_frame('All').T]); T6.to_csv('rev/table_fig6_companion.csv')
print(T6.round(1).to_string())
IM = pd.read_csv(P4 / 'xai_importances_mp.csv', index_col=0); print(IM.shape); print(IM.round(1).to_string())
print('column sums', IM.sum().round(1).tolist())

# %% cell 20
rows = []
for c, f in [('Max-Pressure', 'xai_pipe_mp_approach_level.csv'), ('SAMP', 'xai_pipe_samp_approach_level.csv')]:
    AL = pd.read_csv(P4 / f); AL['city'] = AL.sid.str.split('/').str[0]
    for g, z in list(AL.groupby('city')) + [('All cities', AL)]:
        rows.append(dict(controller=c, city=g, recordings=z.sid.nunique(), approaches=len(z), median_vehicles=z.n.median(), p10=z.pct.quantile(.1), median=z.pct.median(), p90=z.pct.quantile(.9),
                         lower_pct=100 * (z.pct < 0).mean(), clearly_lower_pct=100 * (z.t < -1.96).mean(), clearly_higher_pct=100 * (z.t > 1.96).mean(), t_min=z.t.min(), t_max=z.t.max()))
T6 = pd.DataFrame(rows); T6.to_csv('rev/table_fig6_companion.csv', index=False); print(T6.round(1).to_string(index=False))
I = pd.read_csv(P4 / 'xai_importances_mp.csv', index_col=0).clip(lower=0); I = 100 * I / I.sum()
base = ['b_stop', 'b_stopped_s', 'b_timeloss', 'b_speed']
T8 = I.T.copy(); T8['four_baseline_features'] = T8[base].sum(1); T8['all_other_features'] = 100 - T8['four_baseline_features']
T8 = T8[base + ['four_baseline_features', 'all_other_features']]; T8.to_csv('rev/table_fig8b_companion.csv'); print(T8.round(1).to_string())

# %% cell 21
import glob, time
SO = Path('rev/sim/out')
while not (SO / 'samp_s9_vehicles.csv.gz').exists(): time.sleep(5)
TAB3 = T_ / 'v3_outputs/tables'
KEYS = pd.read_csv(TAB3 / '06C_v3_twin_mpc_choices.csv'); KEYS = KEYS[KEYS.variant == 'ml'][['sid', 'block']].drop_duplicates()
def load(name):
    v = pd.read_csv(SO / f'{name}_vehicles.csv.gz'); v['vid'] = v.vid.astype(str); return v
R = {c: pd.concat([load(f'{c}_s{s}') for s in range(10)], ignore_index=True) for c in ['actuated', 'mp', 'advmp', 'samp']}
print({c: len(v) for c, v in R.items()})
# 1. reproduction of the stored runs (seeds 0-2, SUMO 1.29 vs the version used in the paper)
PROC3 = T_ / 'v3_outputs/processed'; NC = P4 / 'new_controller'
stored = {'actuated': pd.read_csv(PROC3 / '06C_v3_twin_mpc_vehicles.csv.gz').query("plan == 'actuated'"),
          'mp': pd.read_csv(PROC3 / '06C_v3g_maxpressure_heldout_vehicles.csv.gz'), 'samp': pd.read_csv(NC / 'samp_heldout_vehicles.csv.gz'), 'advmp': pd.read_csv(NC / 'advmp_heldout_vehicles.csv.gz')}
rep = []
for c, s_ in stored.items():
    s_ = s_.assign(vid=s_.vid.astype(str)); m = R[c][R[c].seed <= 2].merge(s_[['sid', 'vid', 'seed', 'co2_g', 'timeLoss']], on=['sid', 'vid', 'seed'], suffixes=('', '_old'))
    rep.append(dict(ctrl=c, matched=len(m), new_rows=int((R[c].seed <= 2).sum()), old_rows=len(s_), co2_total_diff_pct=100 * (m.co2_g.sum() / m.co2_g_old.sum() - 1),
                    delay_mean_new=m.timeLoss.mean(), delay_mean_old=m.timeLoss_old.mean(), corr_co2=np.corrcoef(m.co2_g, m.co2_g_old)[0, 1],
                    identical_co2_share=100 * (np.abs(m.co2_g - m.co2_g_old) < 1e-6).mean()))
REP = pd.DataFrame(rep); REP.to_csv('rev/rerun_reproduction_check.csv', index=False); print(REP.round(4).to_string(index=False))
# 2. paired data with status from other actuated seeds
A = R['actuated'].merge(KEYS, on=['sid', 'block']); A['stop'] = (A.waitingCount > 0).astype(float)
Aw = A.pivot_table(index=['sid', 'vid'], columns='seed', values='stop'); Ast = A.pivot_table(index=['sid', 'vid'], columns='seed', values='stopped_s')
def build(c, seeds=range(10)):
    out = []
    for s in seeds:
        v = R[c][R[c].seed == s].merge(KEYS, on=['sid', 'block']); a = A[A.seed == s]
        x = v.merge(a[['sid', 'vid', 'co2_g', 'timeLoss', 'stopped_s', 'waitingCount', 'arrival']], on=['sid', 'vid'], suffixes=('', '_a'))
        oth = [k for k in range(10) if k != s]; two = [(s + 1) % 3 + 3 * (s // 3) if s < 9 else 0, (s + 2) % 3 + 3 * (s // 3) if s < 9 else 1]
        idx = pd.MultiIndex.from_frame(x[['sid', 'vid']])
        x['p_stop9'] = Aw.loc[idx, oth].mean(1).to_numpy(); x['b_stop2'] = Aw.loc[idx, two].mean(1).to_numpy()
        x['cell_seed'] = s; out.append(x)
    X10 = pd.concat(out, ignore_index=True); X10['day'] = X10.sid.str.rsplit('_', n=1).str[0]; X10['d_co2_g'] = X10.co2_g - X10.co2_g_a; X10['d_timeLoss'] = X10.timeLoss - X10.timeLoss_a
    X10['d_stopped_s'] = X10.stopped_s - X10.stopped_s_a; return X10
P10 = {c: build(c) for c in ['mp', 'advmp', 'samp']}
print('day labels', P10['mp'].day.nunique(), 'pairs per controller', {c: len(v) for c, v in P10.items()})

# %% cell 22
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
print(type(P10), getattr(P10,'shape',None))
if isinstance(P10, dict):
    for k,v in P10.items(): print(k, v.shape, list(v.columns)[:30]); break
else:
    print(list(P10.columns)); print(P10.head(3).T)
print(type(R)); 
if isinstance(R, dict):
    for k,v in R.items(): print(k, v.shape, list(v.columns)); break

# %% cell 23
import numpy as np, pandas as pd
print(list(P10['mp'].columns)[30:])
rng = np.random.default_rng(20261216)
days = sorted(P10['mp']['day'].unique()); nd=len(days)
B=2000
DR = rng.integers(0, nd, size=(B, nd))   # day-bootstrap draws (indices), same for all controllers
def day_agg(df, stcol, cond=None):
    # per-day sums of delta in stoppers, non-stoppers, and baseline total
    d = df if cond is None else df[cond(df)]
    g = d.groupby('day')
    s = d[stcol].astype(bool)
    tab = pd.DataFrame({
        'G': (d['d_co2_g']*s).groupby(d['day']).sum(),
        'C': (d['d_co2_g']*(~s)).groupby(d['day']).sum(),
        'T': d['co2_g_a'].groupby(d['day']).sum()}).reindex(days).fillna(0.0)
    return tab.values  # nd x 3
def decomp(tabs):
    # tabs: nd x 3 ; returns point + bootstrap arrays of G,C,net,rho
    pt = tabs.sum(0); G=100*pt[0]/pt[2]; C=100*pt[1]/pt[2]
    bs = tabs[DR].sum(1)  # B x 3
    Gb=100*bs[:,0]/bs[:,2]; Cb=100*bs[:,1]/bs[:,2]
    return dict(G=G,C=C,net=G+C,rho=-G/C), dict(G=Gb,C=Cb,net=Gb+Cb,rho=-Gb/Cb)
def ci(a): return np.percentile(a,[2.5,97.5])
rows=[]; BS={}
for stcol,lab in [('b_stop2','A: other two seeds of the triplet (paper rule)'),('any9','any of other nine seeds'),('maj9','stopped in at least half of other nine seeds')]:
    for c in ['mp','advmp','samp']:
        df=P10[c].copy()
        df['any9']=df['p_stop9']>0; df['maj9']=df['p_stop9']>=0.5
        pt,bs=decomp(day_agg(df,stcol)); BS[(lab,c)]=bs
        r=dict(status=lab,ctrl=c,stopper_share=100*df[stcol].astype(bool).mean())
        for k in ['G','C','net','rho']:
            lo,hi=ci(bs[k]); r[k]=pt[k]; r[k+'_lo']=lo; r[k+'_hi']=hi
        rows.append(r)
    for a,b in [('samp','mp'),('samp','advmp')]:
        d={k:BS[(lab,a)][k]-BS[(lab,b)][k] for k in ['G','C','net','rho']}
        pa=[r for r in rows if r['status']==lab and r['ctrl']==a][0]; pb=[r for r in rows if r['status']==lab and r['ctrl']==b][0]
        r=dict(status=lab,ctrl=f'{a}-{b}')
        for k in ['G','C','net','rho']:
            lo,hi=ci(d[k]); r[k]=pa[k]-pb[k]; r[k+'_lo']=lo; r[k+'_hi']=hi
        rows.append(r)
T10=pd.DataFrame(rows)
pd.set_option('display.width',250)
print(T10.round(2).to_string())
T10.to_csv('rev/tenseed_decomposition.csv',index=False)

# %% cell 24
from scipy.stats import wilcoxon
out=[]
# per-seed net and G/C (paper rule A)
for c in ['mp','advmp','samp']:
    df=P10[c]; s=df['b_stop2'].astype(bool)
    for k,g in df.groupby('seed'):
        T=g['co2_g_a'].sum(); sg=g['b_stop2'].astype(bool)
        out.append(dict(ctrl=c,seed=k,net=100*g['d_co2_g'].sum()/T,G=100*g.loc[sg,'d_co2_g'].sum()/T,C=100*g.loc[~sg,'d_co2_g'].sum()/T,
                        delay=g['d_timeLoss'].mean()))
PS=pd.DataFrame(out)
w=PS.pivot(index='seed',columns='ctrl',values='net')
print(w.round(2).to_string())
print('mean/sd over seeds:\n', w.agg(['mean','std','min','max']).round(2))
print('SAMP better than MP in', int((w['samp']<w['mp']).sum()),'of 10 seeds; better than AdvMP in', int((w['samp']<w['advmp']).sum()))
PS.to_csv('rev/tenseed_per_seed.csv',index=False)
# CI width: seeds 0-2 only vs 0-9 (same day draws)
def net_ci(df):
    t=day_agg(df,'b_stop2'); pt,bs=decomp(t); return pt['net'],ci(bs['net'])
for c in ['mp','advmp','samp']:
    a=net_ci(P10[c][P10[c]['seed']<=2]); b=net_ci(P10[c])
    print(c,'seeds0-2 net %.2f [%.2f,%.2f] width %.2f | seeds0-9 net %.2f [%.2f,%.2f] width %.2f'%(a[0],*a[1],a[1][1]-a[1][0],b[0],*b[1],b[1][1]-b[1][0]))
# SAMP-MP on seeds 0-2 in rerun
d3={}
for c in ['mp','samp','advmp']:
    t=day_agg(P10[c][P10[c]['seed']<=2],'b_stop2'); d3[c]=decomp(t)
for a,b in [('samp','mp'),('samp','advmp')]:
    dd=d3[a][1]['net']-d3[b][1]['net']; print('rerun seeds0-2',a,'-',b,'%.2f [%.2f,%.2f]'%(d3[a][0]['net']-d3[b][0]['net'],*ci(dd)))
# recording-level
rec={}
for c in ['mp','advmp','samp']:
    g=P10[c].groupby('sid'); rec[c]=100*g['d_co2_g'].sum()/g['co2_g_a'].sum()
RC=pd.DataFrame(rec)
for a,b in [('samp','mp'),('samp','advmp'),('advmp','mp')]:
    d=RC[a]-RC[b]; st=wilcoxon(d)
    print(f'recording-level {a}-{b}: median diff {d.median():.2f}, {a} better in {(d<0).sum()}/{len(d)}, Wilcoxon p={st.pvalue:.4f}')
print('recordings with CO2 gain:', {c:int((RC[c]<0).sum()) for c in RC})
RC.to_csv('rev/tenseed_recording_level.csv')
# operational KPIs, 10 seeds, vehicle means and day-bootstrap CI
kp=[]
for c in ['mp','advmp','samp']:
    df=P10[c].copy()
    df['d_stops']=df['waitingCount']-df['waitingCount_a']; df['tt']=df['arrival']-df['depart']; df['tt_a']=df['arrival_a']-df['depart']
    for m,dcol,base in [('delay_s','d_timeLoss','timeLoss_a'),('stopped_s','d_stopped_s','stopped_s_a'),('stops','d_stops','waitingCount_a')]:
        agg=pd.DataFrame({'d':df[dcol].groupby(df['day']).sum(),'b':df[base].groupby(df['day']).sum(),'n':df.groupby('day').size()}).reindex(days).fillna(0).values
        bs=agg[DR].sum(1); pt=agg.sum(0)
        kp.append(dict(ctrl=c,metric=m,per_vehicle=pt[0]/pt[2],pv_lo=ci(bs[:,0]/bs[:,2])[0],pv_hi=ci(bs[:,0]/bs[:,2])[1],pct=100*pt[0]/pt[1],pct_lo=ci(100*bs[:,0]/bs[:,1])[0],pct_hi=ci(100*bs[:,0]/bs[:,1])[1]))
    d=(df['tt']-df['tt_a']); agg=pd.DataFrame({'d':d.groupby(df['day']).sum(),'b':df['tt_a'].groupby(df['day']).sum(),'n':df.groupby('day').size()}).reindex(days).fillna(0).values
    bs=agg[DR].sum(1); pt=agg.sum(0)
    kp.append(dict(ctrl=c,metric='travel_time_s',per_vehicle=pt[0]/pt[2],pv_lo=ci(bs[:,0]/bs[:,2])[0],pv_hi=ci(bs[:,0]/bs[:,2])[1],pct=100*pt[0]/pt[1],pct_lo=ci(100*bs[:,0]/bs[:,1])[0],pct_hi=ci(100*bs[:,0]/bs[:,1])[1]))
KP=pd.DataFrame(kp); print(KP.round(2).to_string()); KP.to_csv('rev/tenseed_operational_kpis.csv',index=False)
print('baseline mean delay (s):', P10['mp']['timeLoss_a'].mean().round(2))

# %% cell 25
import os, glob
OUTD='rev/sim/out'
KEYCOLS=['sid','vid','seed']
ACT=R['actuated'][R['actuated']['seed']<=2][KEYCOLS+['co2_g','timeLoss','stopped_s','waitingCount']].rename(columns={'co2_g':'co2_g_a','timeLoss':'timeLoss_a','stopped_s':'stopped_s_a','waitingCount':'waitingCount_a'})
REF=P10['mp'][P10['mp']['seed']<=2][KEYCOLS+['b_stop2','day']]
def pair_cfg(name):
    v=pd.read_csv(f'{OUTD}/{name}_vehicles.csv.gz')
    v=v[v['seed']<=2]
    m=REF.merge(v[KEYCOLS+['co2_g','timeLoss','stopped_s','waitingCount']],on=KEYCOLS).merge(ACT,on=KEYCOLS)
    m['d_co2_g']=m['co2_g']-m['co2_g_a']; m['d_timeLoss']=m['timeLoss']-m['timeLoss_a']; m['d_stops']=m['waitingCount']-m['waitingCount_a']
    return m
def summarize(m, ref=None):
    pt,bs=decomp(day_agg(m,'b_stop2'))
    r=dict(n=len(m),net=pt['net'],net_lo=ci(bs['net'])[0],net_hi=ci(bs['net'])[1],G=pt['G'],C=pt['C'],rho=pt['rho'],
           delay=m['d_timeLoss'].mean(),stops_pct=100*m['d_stops'].sum()/m['waitingCount_a'].sum())
    if ref is not None:
        d=bs['net']-ref; r['vs_mp']=pt['net']-PT_MP; r['vs_mp_lo'],r['vs_mp_hi']=ci(d)
    return r,bs
# reference: MP and SAMP from rerun seeds 0-2 with same pairing
base={}
for c in ['mp','samp','advmp']:
    m=P10[c][P10[c]['seed']<=2].copy(); m['d_stops']=m['waitingCount']-m['waitingCount_a']
    base[c]=summarize(m)
PT_MP=base['mp'][0]['net']; BS_MP=base['mp'][1]['net']
rows=[dict(config='MP (slot 10 s)',**base['mp'][0]),dict(config='SAMP w=3, D=40 (selected)',**base['samp'][0])]
for name,lab in [('samp_w2_d40','SAMP w=2, D=40'),('samp_w4_d40','SAMP w=4, D=40'),('samp_w3_d20','SAMP w=3, D=20'),('samp_w3_d80','SAMP w=3, D=80'),('samp_w3_dinf','SAMP w=3, whole lane'),('samp_w3_d40_slot5','SAMP w=3, D=40, slot 5 s'),('mp_slot5','MP, slot 5 s')]:
    f=f'{OUTD}/{name}_vehicles.csv.gz'
    if not os.path.exists(f): print('missing',name); continue
    m=pair_cfg(name); r,bs=summarize(m,BS_MP); rows.append(dict(config=lab,**r))
rows[1].update(dict(vs_mp=base['samp'][0]['net']-PT_MP)); 
d=base['samp'][1]['net']-BS_MP; rows[1]['vs_mp_lo'],rows[1]['vs_mp_hi']=ci(d)
AB=pd.DataFrame(rows); print(AB.round(2).to_string())

# %% cell 26
print(P10['mp']['vid'].dtype, R['actuated']['vid'].dtype)
def pair_cfg(name):
    v=pd.read_csv(f'{OUTD}/{name}_vehicles.csv.gz', dtype={'vid':str})
    v=v[v['seed']<=2]
    m=REF.astype({'vid':str}).merge(v[KEYCOLS+['co2_g','timeLoss','stopped_s','waitingCount']],on=KEYCOLS).merge(ACT.astype({'vid':str}),on=KEYCOLS)
    m['d_co2_g']=m['co2_g']-m['co2_g_a']; m['d_timeLoss']=m['timeLoss']-m['timeLoss_a']; m['d_stops']=m['waitingCount']-m['waitingCount_a']
    return m
rows=[dict(config='MP (slot 10 s)',**base['mp'][0]),dict(config='SAMP w=3, D=40 (selected)',**base['samp'][0])]
d=base['samp'][1]['net']-BS_MP; rows[1]['vs_mp']=base['samp'][0]['net']-PT_MP; rows[1]['vs_mp_lo'],rows[1]['vs_mp_hi']=ci(d)
for name,lab in [('samp_w2_d40','SAMP w=2, D=40'),('samp_w4_d40','SAMP w=4, D=40'),('samp_w3_d20','SAMP w=3, D=20'),('samp_w3_d80','SAMP w=3, D=80'),('samp_w3_dinf','SAMP w=3, whole lane'),('samp_w3_d40_slot5','SAMP w=3, D=40, slot 5 s'),('mp_slot5','MP, slot 5 s')]:
    m=pair_cfg(name); r,bs=summarize(m,BS_MP); rows.append(dict(config=lab,**r))
AB=pd.DataFrame(rows); print(AB.round(2).to_string()); AB.to_csv('rev/ablation_samp_mp.csv',index=False)

# %% cell 27
def load(name):
    v=pd.read_csv(f'{OUTD}/{name}_vehicles.csv.gz', dtype={'vid':str}); return v
a8=load('actuated_scale0.8'); a12=load('actuated_scale1.2')
for nm,v in [('0.8',a8),('1.2',a12)]:
    n=v.groupby(['seed']).size().to_dict(); u=v.groupby(['sid','vid']).size().value_counts().to_dict()
    print(nm,'rows per seed',n,'copies per (sid,vid)',u, 'block nan share', v['block'].isna().mean().round(3))
a10=R['actuated']; a10s=a10[a10.seed<=2]
print('1.0 rows per seed', a10s.groupby('seed').size().to_dict(), 'block nan', a10s['block'].isna().mean().round(3))
print(a8[['vid','depart','block','track_id']].head(5)); print(a12[a12.vid.str.contains('dup|_',regex=True)][['vid','depart','block']].head(5))
print('P10 key coverage at 1.0: P10 rows/seed', len(P10['mp'][P10['mp'].seed==0]), 'block notna rows/seed', a10s[(a10s.seed==0)&a10s.block.notna()].shape[0])

# %% cell 28
print(type(KEYS)); 
try: print(KEYS.head() if hasattr(KEYS,'head') else list(KEYS)[:5], len(KEYS))
except Exception as e: print(e)

# %% cell 29
import itertools
DAYMAP=P10['mp'].drop_duplicates('sid').set_index('sid')['day']
def pairs_scale(scale):
    if scale==1.0:
        A=R['actuated'][R['actuated'].seed<=2].copy(); C={c:R[c][R[c].seed<=2].copy() for c in ['mp','advmp','samp']}
    else:
        A=load(f'actuated_scale{scale}'); C={c:load(f'{c}_scale{scale}') for c in ['mp','advmp','samp']}
    A=A.merge(KEYS,on=['sid','block'])
    st=A.pivot_table(index=['sid','vid'],columns='seed',values='waitingCount',aggfunc='first')>0
    out={}
    for c,V in C.items():
        m=V[['sid','vid','seed','co2_g','timeLoss','waitingCount','stopped_s']].merge(A[['sid','vid','seed','co2_g','timeLoss','waitingCount','stopped_s']],on=['sid','vid','seed'],suffixes=('','_a'))
        # rule A: stopped in at least one of the other two seeds
        S=st.reindex(pd.MultiIndex.from_frame(m[['sid','vid']]))
        sv=S.values; seeds=m['seed'].values
        other=np.array([[k for k in range(3) if k!=s] for s in seeds])
        m['b_stop2']=sv[np.arange(len(m)),other[:,0]] | sv[np.arange(len(m)),other[:,1]]
        m['d_co2_g']=m['co2_g']-m['co2_g_a']; m['d_timeLoss']=m['timeLoss']-m['timeLoss_a']; m['d_stops']=m['waitingCount']-m['waitingCount_a']
        m['day']=m['sid'].map(DAYMAP)
        out[c]=m
    return out, A
SC={}
rows=[]
for scale in [0.8,1.0,1.2]:
    P,A=pairs_scale(scale); BSs={}
    for c in ['mp','advmp','samp']:
        pt,bs=decomp(day_agg(P[c],'b_stop2')); BSs[c]=bs
        rows.append(dict(scale=scale,ctrl=c,n=len(P[c]),stopper_share=100*P[c]['b_stop2'].mean(),base_delay=P[c]['timeLoss_a'].mean(),
                         G=pt['G'],C=pt['C'],net=pt['net'],net_lo=ci(bs['net'])[0],net_hi=ci(bs['net'])[1],rho=pt['rho'],
                         delay=P[c]['d_timeLoss'].mean(),stops_pct=100*P[c]['d_stops'].sum()/P[c]['waitingCount_a'].sum()))
    for a,b in [('samp','mp'),('samp','advmp')]:
        d=BSs[a]['net']-BSs[b]['net']; pa=[r for r in rows if r['scale']==scale and r['ctrl']==a][0]['net']; pb=[r for r in rows if r['scale']==scale and r['ctrl']==b][0]['net']
        rows.append(dict(scale=scale,ctrl=f'{a}-{b}',net=pa-pb,net_lo=ci(d)[0],net_hi=ci(d)[1]))
    SC[scale]=P
DS=pd.DataFrame(rows); print(DS.round(2).to_string()); DS.to_csv('rev/demand_scale_sensitivity.csv',index=False)

# %% cell 30
import os, sys, time, zlib
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR'])
src = r'''"""Post hoc robustness test for Reviewer 2 (comment 5): imperfect detection.
Each vehicle on a lane is missed independently with probability PMISS at every decision; for the SAMP term the
distance to the stop line and the speed of detected vehicles get Gaussian errors (sd 2 m and 1 m/s).
w = 1 gives Max-Pressure under the same detection errors (SAMP with w = 1 reproduces Max-Pressure exactly)."""
import os, sys, time, zlib
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR']); sys.path.insert(0, str(WD / 'rev/sim'))
import numpy as np, pandas as pd
import multiprocessing as mp
import p4rev_sim as P
SR = P.SR
SIG_X, SIG_V = 2.0, 1.0
STATE = {'pmiss': 0.0, 'rng': None}
def _det(R, lane):
    ids = R.lane.getLastStepVehicleIDs(lane)
    if not ids: return []
    keep = STATE['rng'].random(len(ids)) >= STATE['pmiss']
    return [v for v, k in zip(ids, keep) if k]
def pressure_noisy(R, mv, w, D, protect):
    lanes = {l for m in mv for l in m}; det = {l: _det(R, l) for l in lanes}; n = {l: len(det[l]) for l in lanes}
    if not protect:
        return float(sum(n[i] - n[o] for i, o in mv))
    a = {}
    for i, _ in mv:
        if i in a: continue
        L = R.lane.getLength(i); c = 0; rng = STATE['rng']
        for vid in det[i]:
            dist = L - R.vehicle.getLanePosition(vid) + rng.normal(0, SIG_X); spd = R.vehicle.getSpeed(vid) + rng.normal(0, SIG_V)
            if dist <= D and spd >= SR.V_MIN: c += 1
        a[i] = c
    return float(sum(n[i] + (w - 1.0) * a[i] - n[o] for i, o in mv))
SR.pressure = pressure_noisy
def _run(j):
    sid, seed, w, D, pmiss = j
    STATE['pmiss'] = pmiss; STATE['rng'] = np.random.default_rng([seed, zlib.crc32(sid.encode()), int(pmiss * 100), int(w)])
    k, d = P.job('samp', sid, seed, 1.0, w, D, 10.0)
    k['pmiss'] = pmiss; k['ctrl'] = 'mp_noisy' if w == 1.0 else 'samp_noisy'
    return k, d
if __name__ == '__main__':
    OUT = WD / 'rev/sim/out'; log = OUT / 'progress.log'
    for pm in (0.1, 0.3):
        for w, nm in ((1.0, 'mp'), (3.0, 'samp')):
            name = f'{nm}_noise{int(pm*100)}'; f = OUT / f'{name}_vehicles.csv.gz'
            if f.exists(): continue
            jobs = [(s, sd, w, 40.0, pm) for s in P.RO.HELD for sd in (0, 1, 2)]; t0 = time.time()
            with mp.get_context('fork').Pool(4, maxtasksperchild=25) as pool: res = pool.map(_run, jobs, chunksize=1)
            pd.concat([r[0] for r in res], ignore_index=True).to_csv(f, index=False)
            with open(log, 'a') as fh: fh.write(f'{time.strftime("%H:%M:%S")} {name} {len(jobs)} runs {time.time()-t0:.0f}s\n')
    print('done')
'''
(WD/'rev/sim/p4rev_noise.py').write_text(src)
import subprocess
r = subprocess.run([sys.executable, str(WD/'rev/sim/p4rev_noise.py')], capture_output=True, text=True, cwd=str(WD))
print(r.returncode); print(r.stdout[-1500:]); print([l for l in r.stderr.splitlines() if 'Error' in l or 'Traceback' in l][-10:])
print(open(WD/'rev/sim/out/progress.log').read().splitlines()[-4:])

# %% cell 31
import os, runpy, sys
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR'])
os.chdir(WD)
g = runpy.run_path(str(WD/'rev/sim/p4rev_noise.py'), run_name='__main__')
print(open(WD/'rev/sim/out/progress.log').read().splitlines()[-4:])

# %% cell 32
rows=[]; BSN={}
# noise-free references (rerun seeds 0-2)
for c,lab in [('mp','MP, perfect detection'),('samp','SAMP, perfect detection')]:
    rows.append(dict(config=lab,**base[c][0])); BSN[lab]=base[c][1]['net']
for pm in (10,30):
    for c in ['mp','samp']:
        m=pair_cfg(f'{c}_noise{pm}'); r,bs=summarize(m); lab=f'{c.upper()}, {pm}% missed'
        rows.append(dict(config=lab,**r)); BSN[lab]=bs['net']
NZ=pd.DataFrame(rows)
for pm in (None,10,30):
    a='SAMP, perfect detection' if pm is None else f'SAMP, {pm}% missed'; b='MP, perfect detection' if pm is None else f'MP, {pm}% missed'
    d=BSN[a]-BSN[b]; i=NZ.index[NZ.config==a][0]; NZ.loc[i,'vs_mp_same_noise']=NZ.loc[i,'net']-NZ.loc[NZ.config==b,'net'].values[0]; NZ.loc[i,'lo'],NZ.loc[i,'hi']=ci(d)
print(NZ[['config','n','net','net_lo','net_hi','G','C','rho','delay','stops_pct','vs_mp_same_noise','lo','hi']].round(2).to_string())
NZ.to_csv('rev/detection_noise_robustness.csv',index=False)

# %% cell 33
import importlib, os, glob, subprocess, sys
for m in ['interpret','lightgbm','xgboost','catboost','shap','sklearn','matplotlib']:
    try: importlib.import_module(m); print(m,'ok')
    except Exception as e: print(m,'MISSING',e)
print(sys.executable)
src='/mnt/project-files/thesis/paper4_xai'
print(sorted(os.path.basename(f) for f in glob.glob(src+'/*.csv'))[:80])
print([os.path.basename(f) for f in glob.glob(src+'/*.json')][:40])
print(open(src+'/xai_sga_core.py').read()[:1500])

# %% cell 34
import os, glob, re, shutil, subprocess, sys
from pathlib import Path
WD=Path(os.environ['CS_WORKDIR']); F=WD/'rev/figs'; (F/'src').mkdir(parents=True,exist_ok=True); W=F/'work'; W.mkdir(exist_ok=True); (W/'figures').mkdir(exist_ok=True)
src=Path('/mnt/project-files/thesis/paper4_xai')
for f in list(src.glob('*.csv'))+list(src.glob('*.json'))+list(src.glob('*.parquet')):
    t=W/f.name
    if not t.exists(): t.symlink_to(f)
for d in ['new_controller','null_controller']:
    if (src/d).exists() and not (W/d).exists(): (W/d).symlink_to(src/d)
bump = r'''
import matplotlib.text as _mt
def _bump(fig, k=float(__import__('os').environ.get('FIG_K', '1.0')), mn=float(__import__('os').environ.get('FIG_MIN', '0'))):
    if getattr(fig, '_bumped', False): return
    for t in fig.findobj(_mt.Text):
        try: t.set_fontsize(max(t.get_fontsize()*k, mn))
        except Exception: pass
    fig._bumped = True
'''
(F/'src/figbump.py').write_text(bump)
print(len(list(W.iterdir())))

# %% cell 35
code = r'''"""Fig. 10 (revision): SAMP against Max-Pressure and Advanced-MP (decomposition) and the SGA heads.
Revision for Scientific Reports: drawn at the printed width (6.6 in), fonts 8.5-10 pt, hatches and line styles that survive grayscale printing."""
import numpy as np, pandas as pd, matplotlib, warnings, sys, os
matplotlib.use('Agg'); warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
sys.path.insert(0, '/mnt/project-files/thesis/paper4_xai'); import xai_sga_core as K
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'hatch.linewidth': 0.8})
BL, OR, GR, TE, LB = '#0072B2', '#D55E00', '#555555', '#009E73', '#56B4E9'
T = pd.read_csv('xai_samp_controllers.csv').set_index('controller')
fig = plt.figure(figsize=(6.6, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.32)
a = fig.add_subplot(gs[0, :]); cats = [('stoppers_pct', 'vehicles that stop'), ('non_pct', 'vehicles that do not stop'), ('net_pct', 'net')]
sty = [('Max-Pressure', BL, '', 'white'), ('Advanced-MP', 'white', '////', BL), ('SAMP', TE, '..', 'black')]
for j, (c, fc, hat, hc) in enumerate(sty):
    for i, (k, lab) in enumerate(cats):
        v = T.loc[c, k]; lo, hi = T.loc[c, k+'_lo'], T.loc[c, k+'_hi']; x = i + (j-1)*0.25
        a.bar(x, v, 0.23, color=fc, edgecolor=hc if hat else 'black', hatch=hat, lw=0.7, label=c if i == 0 else None, zorder=2)
        a.errorbar(x, v, yerr=[[v-lo], [hi-v]], color='k', lw=0.8, capsize=2.2, zorder=3)
        a.text(x, (hi if v > 0 else lo) + (0.7 if v > 0 else -0.7), f'{v:+.1f}'.replace('-', '−'), ha='center', va='bottom' if v > 0 else 'top', fontsize=8.5)
a.axhline(0, c='k', lw=0.7); a.set_xticks(range(3)); a.set_xticklabels([l for _, l in cats], fontsize=9.5); a.set_ylabel('Change in CO$_2$\n(% of baseline total)')
a.set_ylim(-16, 18); a.legend(frameon=False, fontsize=9, loc='upper left', ncol=3, columnspacing=1.2, handlelength=1.8, handleheight=1.0)
[a.spines[s].set_visible(False) for s in ('top', 'right')]; a.grid(axis='y', lw=0.3, alpha=0.5, zorder=0)
H = {c: K.fit_heads(c) for c in ['Max-Pressure', 'SAMP']}
for pi, (head, ttl) in enumerate([(False, 'SGA head: vehicles that do not stop'), (True, 'SGA head: vehicles that stop')]):
    b = fig.add_subplot(gs[1, pi])
    for c, col, ls in [('Max-Pressure', BL, '-'), ('SAMP', TE, '--')]:
        m = H[c][head]; i = K.feat.index('b_timeloss'); d = m.explain_global().data(i)
        e = np.asarray(d['names'], float); s = np.asarray(d['scores'], float) + m.intercept_
        xs = np.repeat(e, 2)[1:-1]; ys = np.repeat(s, 2)
        b.plot(xs, ys, color=col, lw=1.5, ls=ls, label=c); b.axhline(m.intercept_, color=col, lw=0.9, ls=':')
    b.axhline(0, c='k', lw=0.6); b.set_xscale('symlog', linthresh=1); b.set_xlim(0, 120 if head else 30)
    b.set_xlabel('Baseline time loss (s)'); b.set_ylabel('Intercept + time-loss term (g)'); b.set_title(ttl, fontsize=9.5)
    [b.spines[s].set_visible(False) for s in ('top', 'right')]; b.grid(lw=0.3, alpha=0.5)
    if pi == 0: b.legend(frameon=False, fontsize=9, loc='upper right', handlelength=2.4)
    b.text(-0.24, 1.06, '(b)' if pi == 0 else '(c)', transform=b.transAxes, fontweight='bold', fontsize=10)
a.text(-0.1, 1.05, '(a)', transform=a.transAxes, fontweight='bold', fontsize=10)
# Shows: Fig. 10: (a) grouped bars of CO2 change by baseline status for Max-Pressure, Advanced-MP and SAMP; SAMP lowers the non-stopper cost (+5.7 vs +7.1) and the net (-3.6 vs -2.2). (b,c) SGA head shape functions of baseline time loss.
# Methods:
# 1. Bars: paired vehicle-level CO2 change (controller minus actuated) by baseline status, in % of total baseline CO2, from xai_samp_controllers.csv (39 held-out recordings, seeds 0-2).
# 2. Error bars: 95% intervals from the day-level bootstrap (16 recording days).
# 3. Panels b and c: status-gated additive model refitted with the stored settings (xai_sga_core.fit_heads); curve = head intercept + shape function of baseline time loss; dotted lines = head intercepts.
# 4. Horizontal axis of b and c is symmetric-log (linear below 1 s).
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/xai_fig_samp_sga_rev.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
print({c: (round(H[c][False].intercept_, 2), round(H[c][True].intercept_, 2)) for c in H})
'''
from pathlib import Path
import os, subprocess, sys
F=Path(os.environ['CS_WORKDIR'])/'rev/figs'; (F/'src/make_fig_samp_sga_rev.py').write_text(code)
r=subprocess.run([sys.executable, str(F/'src/make_fig_samp_sga_rev.py')], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-800:], r.stderr[-1500:])

# %% cell 36
p=F/'src/make_fig_samp_sga_rev.py'; s=p.read_text()
s=s.replace("a.legend(frameon=False, fontsize=9, loc='upper left', ncol=3, columnspacing=1.2, handlelength=1.8, handleheight=1.0)","a.legend(frameon=False, fontsize=9, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handlelength=1.8, handleheight=1.0)")
s=s.replace("a.text(-0.1, 1.05, '(a)'","a.text(-0.1, 1.08, '(a)'")
p.write_text(s)
r=subprocess.run([sys.executable, str(p)], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-800:])

# %% cell 37
code = r'''"""Figs. 5, 6, 7 and 8 (revision for Scientific Reports): same data and statistics as make_figs_v2.py, drawn at the printed width with 8.5-10 pt fonts
and hatches so that the groups stay distinct in grayscale print."""
import json, sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9.5, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'hatch.linewidth': 0.8})
BL, OR, GR, TE, LB = '#0072B2', '#D55E00', '#555555', '#009E73', '#9DB7CC'
os.makedirs('figures', exist_ok=True)
def save(fig, name): fig.savefig(f'figures/{name}.png', dpi=600, bbox_inches='tight', pad_inches=0.04); plt.close(fig)
which = sys.argv[1:] or ['controllers', 'models', 'approach', 'rank']
if 'controllers' in which:
    D = pd.read_csv('xai_compare_controllers.csv'); D = D[~D.controller.str.startswith('Twin')].reset_index(drop=True)
    lab = ['Max-\nPressure', 'PPO local\n275k', 'PPO look-\nahead 275k', 'PPO look-\nahead 800k']
    order = ['Max-Pressure', 'PPO (275k steps, local detectors)', 'PPO (275k steps, with upstream report)', 'PPO (800k steps, with upstream report)']; D = D.set_index('controller').loc[order]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 6.2), gridspec_kw={'height_ratios': [1.35, 1]})
    x = np.arange(4); w = 0.26
    sty = [('stoppers_pct', BL, '', 'baseline stoppers'), ('non_pct', 'white', '////', 'baseline non-stoppers'), ('net_pct', GR, '..', 'net')]
    for k, (col, c, hat, nm) in enumerate(sty):
        v = D[col].values; lo = D[col+'_lo'].values; hi = D[col+'_hi'].values
        a1.bar(x+(k-1)*w, v, w*0.92, color=c, hatch=hat, edgecolor=OR if hat == '////' else 'black', lw=0.7, label=nm, zorder=2)
        a1.errorbar(x+(k-1)*w, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.2, lw=0.8, zorder=3)
    a1.axhspan(-1.6, 1.6, color='#DDDDDD', alpha=0.6, zorder=0, lw=0, label='placebo band (±1.6%)')
    a1.axhline(0, color='black', lw=0.7); a1.set_xticks(x); a1.set_xticklabels(lab); a1.set_ylabel('Change in CO$_2$\n(% of total baseline CO$_2$)')
    a1.legend(frameon=False, fontsize=9, loc='upper left', ncol=2, columnspacing=1.2, handleheight=1.0); a1.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]
    for i, g in enumerate(D.recordings_with_co2_gain.values): a1.text(i, -18.2, f'{100*g:.0f}%', ha='center', fontsize=9.5, color=TE, fontweight='bold')
    a1.text(-0.45, -15.2, 'recordings with a CO$_2$ gain:', fontsize=9, color=TE, ha='left'); a1.set_ylim(-20, 34)
    v = D.delay_all.values; lo = D.delay_all_lo.values; hi = D.delay_all_hi.values
    a2.bar(x, v, 0.5, color=['white' if q > 0 else TE for q in v], hatch='', edgecolor='black', lw=0.7, zorder=2); a2.errorbar(x, v, yerr=[v-lo, hi-v], fmt='none', ecolor='black', capsize=2.2, lw=0.8, zorder=3)
    a2.axhline(0, color='black', lw=0.7); a2.set_xticks(x); a2.set_xticklabels(lab); a2.set_ylabel('Delay change per vehicle (s)'); a2.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    for i, q in enumerate(v): a2.text(i+0.29, q, f'{q:+.2f} s'.replace('-', '−'), va='center', ha='left', fontsize=8.5)
    a1.text(-0.12, 1.03, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.12, 1.03, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(h_pad=1.5)
    # Shows: Fig. 5: (a) grouped bars of CO2 change for baseline stoppers, non-stoppers and net for Max-Pressure and three PPO agents; (b) delay change per vehicle.
    # Methods:
    # 1. Paired vehicle-level change (controller minus actuated control) on the 39 held-out recordings, seeds 0-2, from xai_compare_controllers.csv.
    # 2. Stopper status from the two other actuated seeds; values in % of the total baseline CO2.
    # 3. Error bars: 95% day-level bootstrap intervals (16 days); grey band: range of the actuated-versus-actuated placebo.
    save(fig, 'xai_v2_fig_controllers_rev')
if 'models' in which:
    M = pd.read_csv('xai_models_mp.csv').sort_values('r2').reset_index(drop=True); nc = json.load(open('xai_pipe_mp.json'))['noise_corr_across_seeds'] if os.path.exists('xai_pipe_mp.json') else 0.46
    I = pd.read_csv('xai_importances_mp.csv', index_col=0).clip(lower=0); I = I/I.sum()
    cols = {'b_stop': 'baseline stop probability', 'b_stopped_s': 'baseline stopped time', 'b_timeloss': 'baseline time loss', 'b_speed': 'baseline speed'}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 7.6), gridspec_kw={'height_ratios': [1, 1.15]})
    short = {'Single feature (baseline time loss, linear)': 'One feature (time loss, linear)', 'Explainable boosting machine': 'Explainable boosting (EBM)', 'Histogram gradient boosting': 'Hist. gradient boosting', 'Neural network (2 x 32)': 'Neural network (2 x 32)'}
    yy = np.arange(len(M)); a1.hlines(yy, M.r2_lo, M.r2_hi, color=LB, lw=2.6, zorder=2); a1.plot(M.r2, yy, 'o', color=BL, ms=5, zorder=3)
    for yv, r in zip(yy, M.r2): a1.text(0.268, yv, f'{r:.3f}', va='center', ha='left', fontsize=8.5)
    a1.set_yticks(yy); a1.set_yticklabels([short.get(m, m) for m in M.model]); a1.set_xlabel('Leave-one-day-out R$^2$ (95% CI over days)')
    a1.axvline(0, color='black', lw=0.7); a1.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a1.spines[s].set_visible(False) for s in ('top', 'right')]; a1.set_xlim(-0.02, 0.30)
    a1.text(0.262, -0.9, f'noise ceiling ≈ {nc:.2f} (cross-seed correlation)', fontsize=9, color=GR, ha='right', va='top', style='italic'); a1.set_ylim(-1.8, len(M)-0.4)
    order = ['LightGBM (TreeSHAP)', 'EBM (native term importance)', 'Explainable boosting machine (permutation)', 'Decision tree (depth 3) (permutation)', 'Ridge regression (permutation)', 'Random forest (permutation)', 'Histogram gradient boosting (permutation)',
             'LightGBM (permutation)', 'XGBoost (permutation)', 'CatBoost (permutation)', 'Neural network (2 x 32) (permutation)']
    nm = {'LightGBM (TreeSHAP)': 'LightGBM, TreeSHAP', 'EBM (native term importance)': 'EBM, native', 'Explainable boosting machine (permutation)': 'EBM, permutation', 'Decision tree (depth 3) (permutation)': 'Tree, permutation', 'Ridge regression (permutation)': 'Ridge, permutation',
          'Random forest (permutation)': 'Random forest, perm.', 'Histogram gradient boosting (permutation)': 'Hist. GB, perm.', 'LightGBM (permutation)': 'LightGBM, perm.', 'XGBoost (permutation)': 'XGBoost, perm.', 'CatBoost (permutation)': 'CatBoost, perm.', 'Neural network (2 x 32) (permutation)': 'Neural net, perm.'}
    I = I[order]; left = np.zeros(len(order)); y2 = np.arange(len(order))[::-1]
    pal = [(OR, ''), (BL, '////'), (TE, '..'), ('#CC79A7', 'xx')]
    for (c, lb), (col, hat) in zip(cols.items(), pal):
        a2.barh(y2, I.loc[c].values, left=left, color=col, hatch=hat, edgecolor='black', lw=0.5, height=0.7, label=lb, zorder=2); left += I.loc[c].values
    a2.barh(y2, 1-left, left=left, color='white', edgecolor='black', lw=0.5, height=0.7, label='all other features', zorder=2)
    for yv, s4 in zip(y2, left): a2.text(s4-0.01, yv, f'{100*s4:.0f}%', ha='right', va='center', fontsize=8.5, color='white', fontweight='bold', bbox=dict(fc='black', ec='none', pad=0.6, alpha=0.55))
    a2.set_yticks(y2); a2.set_yticklabels([nm[o] for o in order]); a2.set_xlim(0, 1); a2.set_xlabel('Share of importance (label: four baseline-experience features together)'); a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.4, -0.16), ncol=3, handleheight=1.0); [a2.spines[s].set_visible(False) for s in ('top', 'right')]
    a1.text(-0.42, 1.03, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.42, 1.03, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(h_pad=2.0)
    # Shows: Fig. 8: (a) leave-one-day-out R2 of eleven predictors for Max-Pressure (0.10 to 0.14); (b) stacked importance shares of eleven explanation outputs, the four baseline-experience features against all others.
    # Methods:
    # 1. Eleven predictors scored by leave-one-day-out R2 with 95% intervals over days (xai_models_mp.csv); the noise ceiling is the cross-seed correlation (xai_pipe_mp.json).
    # 2. Eleven explanation outputs (xai_importances_mp.csv); negative permutation importances clipped at zero, then each column normalised to sum to one.
    # 3. Labels give the summed share of the four baseline-experience features.
    save(fig, 'xai_v2_fig_models_rev')
if 'approach' in which:
    Pb = pd.read_csv('xai_pipe_mp_approach_level.csv').sort_values('pct').reset_index(drop=True); fig, ax = plt.subplots(figsize=(4.4, 3.3))
    cl = [BL if (p < 0 and t < -1.96) else LB if p < 0 else OR if t > 1.96 else '#EBB899' for p, t in zip(Pb.pct, Pb.t)]
    ec = ['black' if abs(t) > 1.96 else 'none' for t in Pb.t]
    ax.bar(Pb.index, Pb.pct, color=cl, edgecolor=ec, linewidth=0.3, width=0.9, zorder=2); ax.axhline(0, color='black', lw=0.7); ax.set_xlabel('Approaches, ordered by effect (n = %d)' % len(Pb)); ax.set_ylabel('Change in CO$_2$ of the approach (%)')
    ax.grid(axis='y', lw=0.3, alpha=0.5, zorder=0); [ax.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    w = (Pb.pct > 0).mean(); sb = (Pb.t < -1.96).mean(); sw = (Pb.t > 1.96).mean()
    ax.text(0.03, 0.97, f'lower CO$_2$: {100*(1-w):.1f}%\n({100*sb:.1f}% clearly)', transform=ax.transAxes, color=BL, fontsize=9, va='top', fontweight='bold')
    ax.text(0.97, 0.04, f'higher CO$_2$: {100*w:.1f}%\n({100*sw:.1f}% clearly)', transform=ax.transAxes, color=OR, fontsize=9, ha='right', fontweight='bold')
    # Shows: Fig. 6: bars of approach-level CO2 change under Max-Pressure ordered by effect (104 approaches); dark outlined bars have |t| > 1.96.
    # Methods:
    # 1. Approach-level paired CO2 change in % of the approach baseline (xai_pipe_mp_approach_level.csv), seeds pooled.
    # 2. t statistic over seeds and vehicles of the approach; |t| > 1.96 is marked as clearly different from zero.
    save(fig, 'xai_v2_fig_approaches_rev')
if 'rank' in which:
    lift = pd.read_csv('xai_pipe_mp_vehicle_lift.csv'); sh = json.load(open('xai_pipe_mp_shap.json'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw={'width_ratios': [1, 1.05]})
    a1.plot(lift.dec+1, lift.mean_pred, 'o--', color=GR, ms=4.5, lw=1.0, label='predicted'); a1.plot(lift.dec+1, lift.mean_obs, 's-', color=BL, ms=4.5, lw=1.3, label='observed')
    a1.axhline(0, color='black', lw=0.7); a1.set_xlabel('Decile of predicted effect\n(1 = largest predicted saving)'); a1.set_ylabel('Mean CO$_2$ change per vehicle (g)')
    a1.legend(frameon=False, fontsize=9); a1.grid(lw=0.3, alpha=0.5); [a1.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    names = {'b_timeloss': 'Baseline time loss', 'b_stop': 'Baseline stop prob.', 'veh_per_h': 'Demand (veh/h)', 'arm_share': 'Approach share', 'b_stopped_s': 'Baseline stopped time', 'b_speed': 'Baseline speed', 'cycle_s': 'Cycle length', 'arm_in': 'Approach index'}
    r = pd.Series(sh['rank']).head(8)[::-1]; top = [k for k in r.index if k in ('b_timeloss', 'b_stop', 'b_stopped_s')]
    a2.barh([names.get(k, k) for k in r.index], r.values, color=[BL if k in top else 'white' for k in r.index], edgecolor='black', lw=0.5, hatch=None, zorder=2); a2.set_xlabel('Mean |SHAP|\n(g CO$_2$ per vehicle)')
    a2.grid(axis='x', lw=0.3, alpha=0.5, zorder=0); [a2.spines[s_].set_visible(False) for s_ in ('top', 'right')]
    a1.text(-0.22, 1.04, '(a)', transform=a1.transAxes, fontweight='bold', fontsize=10); a2.text(-0.62, 1.04, '(b)', transform=a2.transAxes, fontweight='bold', fontsize=10); fig.tight_layout()
    # Shows: Fig. 7: (a) predicted and observed mean CO2 change by decile of predicted effect (LightGBM, leave-one-day-out); (b) mean |SHAP| of the eight leading features.
    # Methods:
    # 1. Out-of-fold predictions grouped in deciles (xai_pipe_mp_vehicle_lift.csv).
    # 2. Mean absolute TreeSHAP values (xai_pipe_mp_shap.json); filled bars = baseline-experience features.
    save(fig, 'xai_v2_fig_ranking_shap_rev')
print('ok')
'''
(F/'src/make_figs_v2_rev.py').write_text(code)
r=subprocess.run([sys.executable, str(F/'src/make_figs_v2_rev.py')], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-1500:])

# %% cell 38
import subprocess, sys
from pathlib import Path
F = Path('rev/figs').resolve()
for s in ['make_fig_samp_schematic_rev.py', 'make_fig_rule_rev.py']:
    r = subprocess.run([sys.executable, str(F/'src'/s)], cwd=str(F/'work'), capture_output=True, text=True); print(s, r.stdout[-600:], r.stderr[-1500:])

# %% cell 39
import subprocess, sys
from pathlib import Path
F = Path('rev/figs').resolve()
for s in ['make_fig_rule_rev.py', 'make_fig_design_rev.py', 'make_fig_architecture_rev.py']:
    r = subprocess.run([sys.executable, str(F/'src'/s)], cwd=str(F/'work'), capture_output=True, text=True); print(s, r.stdout[-400:], r.stderr[-1500:])

# %% cell 40
import subprocess, sys
from pathlib import Path
F = Path('rev/figs').resolve()
r = subprocess.run([sys.executable, str(F/'src'/'make_fig_rule_rev.py')], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-100:], r.stderr[-800:])
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
_helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-lit-review/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
_helper = pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found")
LITREV_DIR = str(_helper.parent)
exec(_helper.read_text())
res = crossref_search(title='Equitable Vehicle Emission-Based Traffic Signal Control', max_results=5)
for p in res['papers']: print(p['doi'], p['year'], p['journal'], '|', p['title'], '|', p['author_names'][:4] if p.get('author_names') else p['authors'])
v = verify_dois(['10.1016/j.atmosenv.2014.08.037', '10.3390/en17195015', '10.1016/j.ifacol.2025.12.027'], full=True)
for k, x in v.items(): print(k, x.get('ok'), x.get('title'), x.get('year'), x.get('journal'), x.get('volume'), x.get('page'), x.get('authors'), x.get('retracted'))

# %% cell 41
import subprocess, sys
from pathlib import Path
F = Path('rev/figs').resolve()
r = subprocess.run([sys.executable, str(F/'src'/'make_fig_related_rev.py')], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-1500:])

# %% cell 42
import subprocess, sys
from pathlib import Path
F = Path('rev/figs').resolve()
r = subprocess.run([sys.executable, str(F/'src'/'make_fig_related_rev.py')], cwd=str(F/'work'), capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-1500:])

# %% cell 43
import pandas as pd, numpy as np
a = pd.read_csv('/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/approach_level_delay_queue.csv')
print(a.shape, a.ctrl.unique())
a30 = a[a.n >= 30]
g = a30.groupby('ctrl').agg(n_app=('d_delay','size'), share_up=('d_delay', lambda x: 100*(x>0).mean()),
                           share_up2=('d_delay', lambda x: 100*(x>2).mean()), med=('d_delay','median'),
                           q_up10=('q_c', 'size'))
g['corr_co2_delay'] = a30.groupby('ctrl').apply(lambda d: np.corrcoef(d.d_co2_pct, d.d_delay/ d.delay_a)[0,1])
g['corr_co2_ddelay'] = a30.groupby('ctrl').apply(lambda d: np.corrcoef(d.d_co2_pct, d.d_delay)[0,1])
g['queue_up10'] = a30.groupby('ctrl').apply(lambda d: 100*((d.q_c - d.q_a)/d.q_a.replace(0,np.nan) > 0.10).mean())
print(g.round(2).to_string())
print(a.n.min(), a.groupby('ctrl').size().to_dict())

# %% cell 44
out = g[['n_app','share_up','share_up2','med','queue_up10','corr_co2_ddelay']].rename(columns={
 'n_app':'approaches_ge30','share_up':'pct_delay_up','share_up2':'pct_delay_up_gt2s','med':'median_delay_change_s',
 'queue_up10':'pct_queue_up_gt10pct','corr_co2_ddelay':'corr_co2pct_vs_delay_change'})
out.round(3).to_csv('rev/approach_level_summary.csv')
import shutil; shutil.copy('rev/approach_level_summary.csv','/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/approach_level_summary.csv')
print(out.round(2))

# %% cell 45
from scipy.stats import wilcoxon
r = pd.read_csv('/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/tenseed_recording_level.csv')
for b in ['mp','advmp']:
    d = r.samp - r[b]
    print(b, 'SAMP better in', int((d<0).sum()), 'of', len(d), 'Wilcoxon p=%.4f' % wilcoxon(r.samp, r[b]).pvalue)
print('recordings with gain', {c:int((r[c]<0).sum()) for c in ['mp','advmp','samp']})
s = pd.read_csv('/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/tenseed_per_seed.csv')
w = s.pivot(index='seed', columns='ctrl', values='net')
print('SAMP<MP seeds', int((w.samp<w.mp).sum()), 'SAMP<AdvMP seeds', int((w.samp<w.advmp).sum()))
print(s.groupby('ctrl')[['net','G','C']].agg(['mean','std','min','max']).round(2))

# %% cell 46
import glob, os
base='/root/claude-science-work/claude-042486f3/rev/sim/out/'
x = pd.read_csv(base+'actuated_s0_vehicles.csv.gz', nrows=5)
print(x.columns.tolist()); print(x.head(3).T)

# %% cell 47
fs = sorted(os.listdir(base)); print(fs[:12], len(fs)); 
import re
print(sorted(set(re.sub(r'_s\d+_vehicles.csv.gz','',f) for f in fs)))

# %% cell 48
rows=[]
cols=['vid','sid','seed','depart','co2_g']
act = pd.concat([pd.read_csv(base+f'actuated_s{k}_vehicles.csv.gz', usecols=cols) for k in range(10)])
act['vid']=act.vid.astype(str)
for c in ['mp','advmp','samp']:
    d = pd.concat([pd.read_csv(base+f'{c}_s{k}_vehicles.csv.gz', usecols=cols) for k in range(10)])
    d['vid']=d.vid.astype(str)
    m = d.merge(act, on=['sid','seed','vid'], suffixes=('_c','_a'))
    dd = m.depart_c - m.depart_a
    rows.append(dict(ctrl=c, n=len(m), mean_depart_diff_s=dd.mean(), share_later_gt1s=100*(dd>1).mean(),
                     share_earlier_gt1s=100*(dd<-1).mean(), p99_abs=np.percentile(dd.abs(),99), max_later=dd.max()))
# insertion delay proxy: actual depart minus earliest depart of the same vehicle across all runs of that seed
ins = pd.DataFrame(rows); print(ins.round(3).to_string())
ins.round(4).to_csv('rev/insertion_delay_check.csv', index=False)
shutil.copy('rev/insertion_delay_check.csv','/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/insertion_delay_check.csv')

# %% cell 49
import subprocess, sys
r = subprocess.run([sys.executable, '../src/make_figs_v2_rev.py'], cwd='rev/figs/work', capture_output=True, text=True)
print(r.returncode, r.stdout[-1500:], r.stderr[-1500:])
shutil.copy('rev/figs/work/figures/xai_v2_fig_controllers_rev.png', '/mnt/project-files/thesis/paper4_xai/figures/xai_v2_fig_controllers_rev.png')
shutil.copy('rev/figs/src/make_figs_v2_rev.py', '/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/code/figures/make_figs_v2_rev.py')

# %% cell 50
print([k for k,v in globals().items() if callable(v) and not k.startswith('_')][:80])
import os; print(sorted(os.listdir('rev/sim/out'))[:40], len(os.listdir('rev/sim/out')))

# %% cell 51
import inspect
for f in (pair_cfg, net_ci, decomp):
    print(inspect.getsource(f)[:1500]); print('-----')
print([k for k in globals() if not k.startswith('_') and not callable(globals()[k])][:80])

# %% cell 52
import os
print([f for f in sorted(os.listdir(OUTD)) if 'slot' in f or 'w2' in f or 'D20' in f])
print(inspect.getsource(day_agg)[:800]); print(inspect.getsource(ci)[:300])

# %% cell 53
m5s=pair_cfg('samp_w3_d40_slot5'); m5m=pair_cfg('mp_slot5')
k=['sid','vid','seed'] if 'sid' in m5s.columns else KEYCOLS
common=m5s[KEYCOLS].merge(m5m[KEYCOLS],on=KEYCOLS)
a=m5s.merge(common,on=KEYCOLS); b=m5m.merge(common,on=KEYCOLS)
pa,ba=decomp(day_agg(a,'b_stop2')); pb,bb=decomp(day_agg(b,'b_stop2'))
dif=ba['net']-bb['net']
print('n',len(m5s),len(m5m),len(common))
print('SAMP5 net %.2f, MP5 net %.2f, diff %.2f [%.2f, %.2f]'%(pa['net'],pb['net'],pa['net']-pb['net'],*ci(dif)))
print('stops pct SAMP5 %.1f MP5 %.1f'%(100*a['d_stops'].sum()/a['waitingCount_a'].sum(),100*b['d_stops'].sum()/b['waitingCount_a'].sum()))

# %% cell 54
lo,hi=ci(dif)
pd.DataFrame([dict(comparison='SAMP w=3 D=40 slot 5 s minus MP slot 5 s',n=len(common),samp_net=pa['net'],mp_net=pb['net'],diff=pa['net']-pb['net'],lo=lo,hi=hi)]).to_csv('rev/ablation_slot5_samp_vs_mp5.csv',index=False)
import shutil; shutil.copy('rev/ablation_slot5_samp_vs_mp5.csv','/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/results/') if os.path.isdir('/mnt/project-files') else print('no project-files in kernel')

# %% cell 55
print(REF.columns.tolist(), len(REF)); print(ACT.columns.tolist(), len(ACT)); print(KEYCOLS, OUTD)
print(inspect.getsource(pairs_scale)[:1500])

# %% cell 56
s=pd.read_csv('rev/status_definition_sensitivity.csv')
print(s[['ctrl','status','G_stop','C_non','ratio','share_stop']].assign(status=s.status.str[:3]).round(3).to_string())

# %% cell 57
from decimal import Decimal, ROUND_HALF_UP
def r(x,nd=1,sign=False):
    q=Decimal(repr(float(x))).quantize(Decimal('1.'+'0'*nd) if nd else Decimal('1'),rounding=ROUND_HALF_UP)
    s=f'{q}'
    if s.startswith('-'): s='−'+s[1:]
    elif sign and float(q)!=0: s='+'+s
    return s
f6=pd.read_csv('rev/table_fig6_companion.csv')
for _,x in f6.iterrows():
    mv=x.median_vehicles; mv=str(int(mv)) if mv==int(mv) else str(mv)
    print(f"| {x.controller} | {x.city} | {int(x.recordings)} | {int(x.approaches)} | {mv} | {r(x.p10,1,True)} | {r(x['median'],1,True)} | {r(x.p90,1,True)} | {r(x.lower_pct)} | {r(x.clearly_lower_pct)} | {r(x.clearly_higher_pct)} |")
f8=pd.read_csv('rev/table_fig8b_companion.csv',index_col=0)
for k,x in f8.iterrows():
    print(k, '|', ' | '.join(r(max(v,0) if abs(v)<1e-9 else v) for v in x.values))
