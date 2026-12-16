"""Batch reruns for the Paper 4 revision. One file per configuration in rev/sim/out; finished configurations are skipped.
Order: (1) ten seeds of the four controllers at observed demand, (2) SAMP ablations post hoc (seeds 0-2), (3) demand 0.8 / 1.2 (seeds 0-2)."""
import os, sys, time, json
from pathlib import Path
WD = Path(os.environ['CS_WORKDIR']); sys.path.insert(0, str(WD / 'rev/sim'))
import pandas as pd
import multiprocessing as mp
def _run(j):
    return P.job(*j)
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
    with mp.get_context("fork").Pool(4, maxtasksperchild=25) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(f, index=False)
    dd = [r[1] for r in res if len(r[1])]
    if dd: pd.concat(dd, ignore_index=True).to_csv(OUT / f'{name}_decisions.csv.gz', index=False)
    with open(log, 'a') as fh: fh.write(f'{time.strftime("%H:%M:%S")} {name} {len(jobs)} runs {time.time()-t0:.0f}s\n')
print('done')
