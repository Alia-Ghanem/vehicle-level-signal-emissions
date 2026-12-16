"""Safe, fast TraCI start for parallel SUMO runs (imported inside the joblib worker that calls it).

1. traci polls the SUMO port every 50 ms instead of sleeping 1 s per connection attempt.
2. Parallel workers must never share a port: traci.start's default "free port" check is racy (two workers can pick the
   same port before either SUMO binds it, and one client then talks to the other worker's simulation). Ports are
   therefore drawn from a range reserved for the calling process (by PID), and every connection is verified: the
   connected simulation must know all expected signal programs and have the expected network boundary; otherwise the
   run is restarted on another port.
"""
import itertools
import os
import uuid

import traci
import traci.main as _tm

if not getattr(_tm.connect, "_fast", False):
    _connect = _tm.connect

    def _fast_connect(port=8813, numRetries=60, host="localhost", proc=None, waitBetweenRetries=1, *a, **k):
        return _connect(port, max(numRetries, 200), host, proc, 0.05, *a, **k)

    _fast_connect._fast = True
    _tm.connect = _fast_connect

_COUNTER = itertools.count()


def _port():
    # 10000-30799: below the Linux ephemeral range (32768+), so a port is never taken by an outgoing client socket
    return 10000 + (os.getpid() % 1300) * 16 + next(_COUNTER) % 16


def start(cmd, programs, boundary=None, tls="C", attempts=8):
    """Start SUMO with TraCI on a process-reserved port and return (label, connection) after verifying the simulation."""
    last = None
    for _ in range(attempts):
        label = uuid.uuid4().hex
        try:
            traci.start(cmd, port=_port(), label=label)
            con = traci.getConnection(label)
            known = {lg.programID for lg in con.trafficlight.getAllProgramLogics(tls)}
            ok = set(programs) <= known
            if ok and boundary is not None:
                b = con.simulation.getNetBoundary()
                ok = all(abs(x - y) < 0.5 for x, y in zip((*b[0], *b[1]), boundary))
            if ok:
                return label, con
            last = f"connected to a foreign simulation (programs {sorted(known)})"
        except Exception as e:                                # noqa: BLE001
            last = repr(e)
        try:
            traci.switch(label); traci.close()
        except Exception:                                     # noqa: BLE001
            pass
    raise RuntimeError(f"SUMO/TraCI start failed after {attempts} attempts: {last}")
