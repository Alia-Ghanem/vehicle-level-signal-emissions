"""SUMO digital twin of each SinD intersection (v2).

Everything is derived from the SinD recordings processed in 01_v2:
  * network   : one node per approach arm at the observed bearing and field-of-view distance, lane counts from the
                lateral spread of entry / exit points, one traffic-light junction in the centre (netconvert);
  * demand    : every observed moving car / bus / truck is replayed with its observed entry time, entry arm and exit arm;
  * control   : the observed light log (on the track clock, 01_v2 alignment) is replayed second by second as one long
                static program; alternative plans (Webster, forecast-informed Webster, actuated) use the same 2-phase
                structure found in the data (every SinD site runs two vehicle phase groups);
  * emissions : SUMO trajectories (FCD, 0.5 s) go through exactly the same VSP -> MOVES operating mode -> NeuralMOVES /
                MOVESTAR chain as the observed trajectories (dtv2_core), so simulated and observed emissions are comparable.

Requires `pip install eclipse-sumo sumolib` (or a SUMO install with SUMO_HOME set).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

import dtv2_core as C

try:
    import sumo as _sumo_pkg
    SUMO_HOME = os.environ.get("SUMO_HOME", _sumo_pkg.SUMO_HOME)
except Exception:  # pragma: no cover
    SUMO_HOME = os.environ.get("SUMO_HOME", "")
import sumolib  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""
SUMO_BIN = os.path.join(SUMO_HOME, "bin", "sumo" + EXE)
NETCONVERT = os.path.join(SUMO_HOME, "bin", "netconvert" + EXE)

STEP = 0.5                 # simulation step (s)
EDGE_SPEED = 13.89         # 50 km/h urban limit; drivers' speed is calibrated through speedFactor
LANE_W = 3.2
SAT_FLOW = 1800.0          # veh / h / lane (HCM base saturation flow, used only for Webster plans)
LOST_PER_PHASE = 4.0       # s
YELLOW = 3.0
MOTOR = ["car", "bus", "truck"]
HEAVY = {"truck": dict(length=7.0, accel_f=0.6, decel_f=0.8, vclass="truck"),
         "bus": dict(length=11.0, accel_f=0.5, decel_f=0.8, vclass="bus")}

# calibration parameters (Krauss car-following + speed factor), bounds used by 05B_v2
PARAMS = ["accel", "decel", "tau", "minGap", "speedFactor", "sigma"]
BOUNDS = np.array([[1.0, 3.5], [2.5, 6.0], [0.5, 2.0], [1.0, 3.5], [0.5, 1.3], [0.0, 0.8]])
DEFAULT = dict(accel=2.6, decel=4.5, tau=1.0, minGap=2.5, speedFactor=1.0, sigma=0.5)   # SUMO defaults


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
def _circmean(a):
    return float(np.angle(np.mean(np.exp(1j * np.asarray(a)))))


def scene_geometry(trk_s: pd.DataFrame, audit_row: pd.Series) -> dict:
    """Arm bearings, lengths and lane counts of one recording from the entry / exit points of moving motor vehicles."""
    cx, cy = float(audit_row.centre_x), float(audit_row.centre_y)
    th0 = math.radians(float(audit_row.theta0_deg))
    m = trk_s[trk_s.cls.isin(MOTOR) & ~trk_s.parked]
    arms = {}
    for a in range(4):
        ins = m[(m.arm_in == a) & m.entered_in_recording]
        outs = m[m.arm_out == a]
        if len(ins) + len(outs) < 5:
            continue
        pts_in = np.c_[ins.x0 - cx, ins.y0 - cy]; pts_out = np.c_[outs.x1 - cx, outs.y1 - cy]
        allp = np.r_[pts_in, pts_out]
        bearing = _circmean(np.arctan2(allp[:, 1], allp[:, 0])) if len(allp) else th0 + a * math.pi / 2
        u = np.array([math.cos(bearing), math.sin(bearing)]); nrm = np.array([-u[1], u[0]])

        def lanes(p):
            if len(p) < 8:
                return 1
            lat = p @ nrm
            spread = np.percentile(lat, 90) - np.percentile(lat, 10)
            return int(np.clip(round(spread / LANE_W) + 1, 1, 5))
        L = np.median(np.r_[np.linalg.norm(pts_in, axis=1), np.linalg.norm(pts_out, axis=1)]) if len(allp) else 50.0
        arms[a] = dict(bearing=bearing, length=float(np.clip(L, 25, 150)), lanes_in=lanes(pts_in), lanes_out=lanes(pts_out),
                       n_in=len(ins), n_out=len(outs))
    return {"cx": cx, "cy": cy, "arms": arms}


def build_net(geom: dict, workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    nod = ['<nodes>', '  <node id="C" x="0" y="0" type="traffic_light" tl="C"/>']
    edg = ['<edges>']
    for a, g in geom["arms"].items():
        x, y = g["length"] * math.cos(g["bearing"]), g["length"] * math.sin(g["bearing"])
        nod.append(f'  <node id="A{a}" x="{x:.2f}" y="{y:.2f}" type="priority"/>')
        if g["n_in"] > 0:
            edg.append(f'  <edge id="arm{a}_in" from="A{a}" to="C" numLanes="{g["lanes_in"]}" speed="{EDGE_SPEED}" width="{LANE_W}"/>')
        if g["n_out"] > 0:
            edg.append(f'  <edge id="arm{a}_out" from="C" to="A{a}" numLanes="{g["lanes_out"]}" speed="{EDGE_SPEED}" width="{LANE_W}"/>')
    nod.append('</nodes>'); edg.append('</edges>')
    (workdir / "net.nod.xml").write_text("\n".join(nod)); (workdir / "net.edg.xml").write_text("\n".join(edg))
    net = workdir / "net.net.xml"
    subprocess.run([NETCONVERT, "-n", str(workdir / "net.nod.xml"), "-e", str(workdir / "net.edg.xml"), "-o", str(net),
                    "--no-turnarounds", "true", "--tls.default-type", "static", "--junctions.corner-detail", "5",
                    "--no-warnings", "true"], check=True, capture_output=True)
    return net


def tls_links(net_path: Path) -> pd.DataFrame:
    """Link index -> (entry arm, exit arm, direction) of the centre traffic light."""
    net = sumolib.net.readNet(str(net_path), withPrograms=True)
    rows = []
    for inl, outl, idx in net.getTLS("C").getConnections():
        fe, te = inl.getEdge().getID(), outl.getEdge().getID()
        conn = [c for c in inl.getOutgoing() if c.getToLane() == outl]
        rows.append({"link": idx, "from": fe, "to": te, "arm_in": int(fe[3]), "arm_out": int(te[3]),
                     "dir": conn[0].getDirection() if conn else "s"})
    return pd.DataFrame(rows).drop_duplicates("link").sort_values("link").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Signal programs
# ----------------------------------------------------------------------------------------------
def phase_groups(audit_row: pd.Series, arms) -> dict:
    """arm -> phase group (0/1). Arms controlled by the same light channel share a group (01_v2 data-driven mapping)."""
    try:
        amap = {int(k): v[0] for k, v in json.loads(audit_row.arm_channel_map).items() if v}
    except Exception:
        amap = {}
    chans = sorted(set(amap.values()))
    grp = {}
    for a in arms:
        if a in amap and len(chans) >= 2:
            grp[a] = 0 if amap[a] == chans[0] else 1
        else:
            grp[a] = a % 2                       # opposite arms share a phase
    if len(set(grp.values())) < 2:
        grp = {a: a % 2 for a in arms}
    return grp


def _link_char(state_code, direction, rtor):
    if state_code == 1:
        return "g" if direction in ("l", "L") else "G"
    if state_code == 3:
        return "y"
    if direction in ("r", "R") and rtor:
        return "s"                               # right turn on red after stopping (allowed in China)
    return "r"


def replay_program(sig: C.Signal, audit_row: pd.Series, links: pd.DataFrame, t_end: float, rtor=True) -> str:
    """The observed light log as one static tlLogic (phase per change in any channel), plays once over the simulation."""
    amap = {int(k): v for k, v in json.loads(audit_row.arm_channel_map).items() if v}
    col = {c: i for i, c in enumerate(sig.veh_cols)}
    cyc = float(audit_row.cycle_s) if np.isfinite(audit_row.cycle_s) else 90.0
    t = np.r_[0.0, sig.t[(sig.t > 0) & (sig.t < t_end)], t_end]
    phases = []
    for t0, t1 in zip(t[:-1], t[1:]):
        if t1 - t0 < 0.05:
            continue
        tq = t0 + 1e-6
        if tq < sig.t[0]:                       # before the first logged change: same point one or more cycles later
            tq += math.ceil((sig.t[0] - tq) / cyc) * cyc
        i = max(np.searchsorted(sig.t, tq, side="right") - 1, 0)
        st = sig.veh[i]
        s = "".join(_link_char(int(st[col[amap[a][0]]]) if a in amap else 1, d, rtor) for a, d in zip(links.arm_in, links.dir))
        if phases and phases[-1][1] == s:
            phases[-1][0] += t1 - t0
        else:
            phases.append([t1 - t0, s])
    ph = "\n".join(f'    <phase duration="{d:.2f}" state="{s}"/>' for d, s in phases)
    return f'<additional>\n  <tlLogic id="C" type="static" programID="replay" offset="0">\n{ph}\n  </tlLogic>\n</additional>'


def ped_min_green(geom: dict, grp: dict) -> dict:
    """Minimum green per phase so pedestrians walking with it can cross: 7 s walk + crossing width / 1.2 m/s.
    While one phase group has green, pedestrians cross the roads of the other group."""
    w = {a: (g["lanes_in"] + g["lanes_out"]) * LANE_W for a, g in geom["arms"].items()}
    return {ph: 7.0 + max([w[a] for a in grp if grp[a] != ph] or [0.0]) / 1.2 for ph in (0, 1)}


def webster(flows_vph: dict, lanes: dict, grp: dict, c_bounds=(40.0, 120.0), min_green: dict | None = None):
    """Webster (1958) optimal cycle and green split for a 2-phase plan. flows_vph: arm -> arrivals per hour.
    Greens are raised to the pedestrian minimum when needed (the cycle grows accordingly)."""
    y = {}
    for g in (0, 1):
        y[g] = max([flows_vph.get(a, 0.0) / max(lanes.get(a, 1), 1) / SAT_FLOW for a in grp if grp[a] == g] or [0.0])
    Y = min(sum(y.values()), 0.9)
    L = 2 * LOST_PER_PHASE
    cyc = float(np.clip((1.5 * L + 5) / (1 - Y), *c_bounds))
    eff = cyc - L
    mg = min_green or {0: 10.0, 1: 10.0}
    if Y <= 1e-6:
        g = {0: eff / 2, 1: eff / 2}
    else:
        g = {k: eff * v / sum(y.values()) for k, v in y.items()}
    g = {k: max(v, mg[k]) for k, v in g.items()}
    return sum(g.values()) + L, g


def plan_states(links, grp, rtor=True):
    """State strings for: phase-0 green, phase-0 yellow, phase-1 green, phase-1 yellow."""
    def s(green_grp, yellow):
        out = []
        for a, d in zip(links.arm_in, links.dir):
            code = (3 if yellow else 1) if grp.get(a, a % 2) == green_grp else 0
            out.append(_link_char(code, d, rtor))
        return "".join(out)
    return [s(0, False), s(0, True), s(1, False), s(1, True)]


def blockwise_program(blocks: list, links, grp, t_end, prog_id="plan", fallback: str | None = None, rtor=True) -> str:
    """blocks: list of (t_start, t_stop, (cycle, {0: g0, 1: g1}) or None). Whole cycles are laid end to end; a block
    whose plan is None copies the replay phases of that period from `fallback` (an XML string from replay_program)."""
    st = plan_states(links, grp, rtor)
    rep = []
    if fallback is not None:
        root = ET.fromstring(fallback)
        tt = 0.0
        for p in root.iter("phase"):
            d = float(p.get("duration")); rep.append((tt, tt + d, p.get("state"))); tt += d
    phases, t = [], 0.0
    for b0, b1, plan in blocks:
        if plan is None:
            for r0, r1, s in rep:
                lo, hi = max(r0, t), min(r1, b1)
                if hi - lo > 0.05:
                    phases.append((hi - lo, s))
            t = max(t, b1)
            continue
        cyc, g = plan
        while t < b1 - 1e-6:
            for d, s in [(g[0] + LOST_PER_PHASE - YELLOW, st[0]), (YELLOW, st[1]), (g[1] + LOST_PER_PHASE - YELLOW, st[2]), (YELLOW, st[3])]:
                phases.append((d, s)); t += d
    if t < t_end:
        phases.append((t_end - t + 1, phases[-1][1] if phases else st[0]))
    ph = "\n".join(f'    <phase duration="{d:.2f}" state="{s}"/>' for d, s in phases if d > 0.05)
    return f'<additional>\n  <tlLogic id="C" type="static" programID="{prog_id}" offset="0">\n{ph}\n  </tlLogic>\n</additional>'


def actuated_program(links, grp, rtor=True, min_g=None, max_g=60) -> str:
    st = plan_states(links, grp, rtor)
    mg = min_g or {0: 10.0, 1: 10.0}
    ph = (f'    <phase duration="30" minDur="{mg[0]:.1f}" maxDur="{max(max_g, mg[0] + 10):.1f}" state="{st[0]}"/>\n'
          f'    <phase duration="{YELLOW}" state="{st[1]}"/>\n'
          f'    <phase duration="30" minDur="{mg[1]:.1f}" maxDur="{max(max_g, mg[1] + 10):.1f}" state="{st[2]}"/>\n'
          f'    <phase duration="{YELLOW}" state="{st[3]}"/>')
    return (f'<additional>\n  <tlLogic id="C" type="actuated" programID="actuated" offset="0">\n'
            f'    <param key="max-gap" value="3.0"/>\n    <param key="detector-gap" value="2.0"/>\n{ph}\n  </tlLogic>\n</additional>')


# ----------------------------------------------------------------------------------------------
# Demand
# ----------------------------------------------------------------------------------------------
def replay_vehicles(trk_s: pd.DataFrame, geom: dict, scale=1.0, seed=0) -> pd.DataFrame:
    """Observed moving motor vehicles with a valid entry and exit arm. scale != 1 removes or duplicates vehicles at
    random (duplicates enter within +-30 s of the original), keeping the observed OD and class mix."""
    m = trk_s[trk_s.cls.isin(MOTOR) & ~trk_s.parked & trk_s.arm_in.notna() & trk_s.arm_out.notna()].copy()
    a_in = [a for a, g in geom["arms"].items() if g["n_in"] > 0]; a_out = [a for a, g in geom["arms"].items() if g["n_out"] > 0]
    m = m[(m.arm_in != m.arm_out) & m.arm_in.isin(a_in) & m.arm_out.isin(a_out)]
    m["arm_in"] = m.arm_in.astype(int); m["arm_out"] = m.arm_out.astype(int)
    m["depart"] = np.where(m.entered_in_recording, m.t0, 0.0)
    m["vid"] = m.track_id.astype(str)
    rng = np.random.default_rng(seed)
    if scale < 1:
        m = m[rng.random(len(m)) < scale]
    elif scale > 1:
        k = scale - 1
        extra = m.sample(frac=min(k, 1.0), replace=False, random_state=seed) if k <= 1 else m.sample(frac=k, replace=True, random_state=seed)
        extra = extra.assign(depart=np.clip(extra.depart + rng.uniform(-30, 30, len(extra)), 0, None),
                             vid=[f"x{i}_{v}" for i, v in enumerate(extra.vid)])
        m = pd.concat([m, extra], ignore_index=True)
    return m.sort_values("depart").reset_index(drop=True)


def write_routes(veh: pd.DataFrame, p: dict, path: Path):
    lines = ["<routes>"]
    common = f'carFollowModel="Krauss" tau="{p["tau"]:.3f}" minGap="{p["minGap"]:.3f}" speedFactor="{p["speedFactor"]:.3f}" speedDev="0.1" sigma="{p["sigma"]:.3f}"'
    lines.append(f'  <vType id="car" vClass="passenger" length="4.8" accel="{p["accel"]:.3f}" decel="{p["decel"]:.3f}" {common}/>')
    for k, h in HEAVY.items():
        lines.append(f'  <vType id="{k}" vClass="{h["vclass"]}" length="{h["length"]}" accel="{p["accel"] * h["accel_f"]:.3f}" '
                     f'decel="{p["decel"] * h["decel_f"]:.3f}" {common}/>')
    for r in veh.itertuples():
        lines.append(f'  <trip id="{r.vid}" type="{r.cls}" depart="{r.depart:.2f}" from="arm{r.arm_in}_in" to="arm{r.arm_out}_out" '
                     f'departLane="best" departSpeed="max" departPos="base"/>')
    lines.append("</routes>")
    path.write_text("\n".join(lines))


# ----------------------------------------------------------------------------------------------
# Run + read outputs
# ----------------------------------------------------------------------------------------------
def run(net: Path, veh: pd.DataFrame, params: dict, tll_xml: str, t_end: float, workdir: Path, seed=0, keep=False) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    rou, add = workdir / "r.rou.xml", workdir / "t.add.xml"
    fcd, tri = workdir / "fcd.xml", workdir / "trip.xml"
    write_routes(veh, params, rou)
    add.write_text(tll_xml)
    cmd = [SUMO_BIN, "-n", str(net), "-r", str(rou), "-a", str(add), "--begin", "0", "--end", f"{t_end + 600:.0f}",
           "--step-length", str(STEP), "--fcd-output", str(fcd), "--fcd-output.acceleration", "true",
           "--tripinfo-output", str(tri), "--tripinfo-output.write-unfinished", "true", "--seed", str(seed),
           "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true",
           "--time-to-teleport", "300", "--ignore-route-errors", "true"]
    subprocess.run(cmd, check=True, capture_output=True)
    f = read_fcd(fcd)
    tr = read_tripinfo(tri)
    if not keep:
        for p in (fcd, tri, rou):
            p.unlink(missing_ok=True)
    return {"fcd": f, "trip": tr}


def read_fcd(path: Path) -> pd.DataFrame:
    rows = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "timestep":
            t = float(el.get("time"))
            for v in el.iter("vehicle"):
                rows.append((t, v.get("id"), v.get("type"), float(v.get("speed")), float(v.get("acceleration", 0.0)), v.get("lane")))
            el.clear()
    return pd.DataFrame(rows, columns=["t", "vid", "cls", "speed", "acc", "lane"])


def read_tripinfo(path: Path) -> pd.DataFrame:
    rows = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag == "tripinfo":
            rows.append({k: el.get(k) for k in ["id", "depart", "arrival", "duration", "routeLength", "waitingTime", "waitingCount", "timeLoss", "vType"]})
            el.clear()
    t = pd.DataFrame(rows).rename(columns={"id": "vid", "vType": "cls"})
    for c in ["depart", "arrival", "duration", "routeLength", "waitingTime", "waitingCount", "timeLoss"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["cls"] = t.cls.str.split("@").str[0]
    return t


def emissions_from_fcd(f: pd.DataFrame, rates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Same chain as the observed data: VSP -> MOVES opmode -> NeuralMOVES CO2 (+ MOVESTAR NOx where rates are given)."""
    f = f.sort_values(["vid", "t"]).copy()
    out = []
    for cls, d in f.groupby("cls"):
        if cls not in C.VSP_COEF:
            continue
        v, a = d.speed.to_numpy(), d.acc.to_numpy(); vid = d.vid.to_numpy()
        s1 = np.r_[False, vid[1:] == vid[:-1]]; s2 = np.r_[False, False, vid[2:] == vid[:-2]]
        a1 = np.where(s1, np.r_[0, a[:-1]], 0.0); a2 = np.where(s2, np.r_[0, 0, a[:-2]], 0.0)
        vv = C.vsp(cls, v, a)
        om = C.opmode(v, a, vv, a1, a2)
        e = pd.DataFrame({"t": d.t.to_numpy(), "vid": vid, "cls": cls, "opmode": om,
                          "co2_g": C.nm_co2_gps(cls, v, a) * STEP, "km": v * STEP / 1000.0})
        if rates is not None and cls in set(rates.cls):
            r = rates[rates.cls == cls].set_index("opmode").NOx_g_h
            e["nox_g"] = pd.Series(om).map(r).fillna(0).to_numpy() * STEP / 3600.0
        else:
            e["nox_g"] = np.nan
        out.append(e)
    return pd.concat(out, ignore_index=True)


def vehicle_kpis(res: dict, veh: pd.DataFrame, rates=None, block_s=300.0) -> pd.DataFrame:
    """Per simulated vehicle: entry block, travel time, delay, stops, stopped time, distance, CO2, NOx."""
    f, tr = res["fcd"], res["trip"]
    g = f.groupby("vid")
    k = pd.DataFrame({"pres_s": g.size() * STEP, "stopped_s": g.speed.apply(lambda s: (s < C.STOP_SPEED).sum() * STEP),
                      "km": g.speed.sum() * STEP / 1000.0})
    em = emissions_from_fcd(f, rates).groupby("vid")[["co2_g", "nox_g"]].sum(min_count=1)
    k = k.join(em).join(tr.set_index("vid")[["depart", "arrival", "duration", "timeLoss", "waitingCount"]])
    k = k.join(veh.set_index("vid")[["arm_in", "arm_out", "cls", "track_id"]], how="inner")
    k["block"] = (k.depart // block_s).astype(int)
    k["mean_speed"] = k.km * 1000 / k.pres_s.clip(lower=STEP)
    return k.reset_index()


def observed_vehicle_kpis(veh: pd.DataFrame, block_s=300.0) -> pd.DataFrame:
    o = veh.copy()
    o["pres_s"] = o.t1 - o.t0; o["block"] = (o.depart // block_s).astype(int)
    o["mean_speed"] = o.path_m / o.pres_s.clip(lower=0.1)
    return o[["vid", "track_id", "cls", "arm_in", "arm_out", "block", "pres_s", "stopped_s", "mean_speed", "n_stops", "path_m", "t1"]]


def temp_dir(prefix="dtsumo_"):
    return Path(tempfile.mkdtemp(prefix=prefix))


def clean(p: Path):
    shutil.rmtree(p, ignore_errors=True)
