"""Post hoc robustness test for Reviewer 2 (comment 5): imperfect detection.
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
