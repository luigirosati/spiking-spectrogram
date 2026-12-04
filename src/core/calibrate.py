"""
calibrate.py — calibration and evaluation of one network (one params.yaml) in NEST.

calibrate
    1. design frequencies: each LP group's f so that its half-increment cutoff falls on its
       boundary (probes.fit_design_f; skipped with calibration.fit_f = false); a network of order
       > 1 then calibrates its relay layers at the final f: r0, g (and linear range, spike cost)
    2. group check: shape of every group at the final f (fc½ / boundary, tails, law)
    3. dets: every band's det for every point of the reference-weight grid, on the calibration
       windows of all signal families (in chunks of calibration.chunk windows)
    4. per band: read-out p̂ = a·count + b by weighted least squares (each family's weight in
       calibration.families shared by its windows), and the weight point with the lowest
       family-weighted MAE of p̂ among those whose decoded tones more than leak_oct octaves
       outside the band stay ≤ leak_max and whose peak rate stays ≤ rate_max
    → calibrated.json (everything needed to rebuild the network), calibration.csv, groups.csv,
      relays.csv (order > 1), calibration_counts.npz (every weight point's counts: re-select
      offline); then evaluate on the evaluation windows.
reselect
    step 4 again on a run's calibration_counts.npz with a changed protocol (calibration.*:
    leak_oct, leak_max, rate_max, families, …) — no simulation — then evaluate.
evaluate
    the calibrated network on every family's evaluation windows: per band × family MAE, bias,
    Pearson(count, p) → evaluation.csv and a printed table.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from src.core.common import load_band_config, write_csv, tone_masks, pearson_rows, wls_rows
from .params import REPO, group_specs, allpass_spec, parse_override, set_path
from .model import Net, build_group, build_det
from .probes import calib_relays, group_probe, fit_design_f
from . import data


def layout(boundaries):
    """Bands and the populations they read, from the band edges [0, b1, …, f_max]."""
    K = len(boundaries) - 1
    key = lambda b: f"{b:g}"
    bands = []
    for k in range(K):
        lo, hi = boundaries[k], boundaries[k + 1]
        if k == 0:
            bands.append(dict(name="band_0", kind="lowpass", f_lo=lo, f_hi=hi, read=key(hi)))
        elif k < K - 1:
            bands.append(dict(name=f"band_{k}", kind="bandpass", f_lo=lo, f_hi=hi, exc=key(hi), inh=key(lo)))
        else:
            bands.append(dict(name=f"band_{k}", kind="highpass", f_lo=lo, f_hi=hi, exc="AP", inh=key(lo)))
    return bands


def weight_grid(cal):
    return [(float(a), float(b)) for a in cal["w_exc_grid"] for b in cal["w_inh_grid"]]


SEED_ROLES = {"cal": (0, 0), "eval": (7, 10000), "inference": (19, 70000)}     # (rule v0, rule v1) offsets


def seed_rule(P):
    return P.get("seed_rule", "v0")


def kernel_seed(spec, role):
    """Base NEST kernel seed of a run for a role (chunks add their first window index). Rule v0:
    draw + a small offset (roles of different draws can coincide); v1: 100000·draw + 10000·role."""
    v0, v1 = SEED_ROLES[role]
    d = int(spec["seed"])
    return 100000 * d + v1 if seed_rule(spec["params"]) == "v1" else d + v0


def det_draw_seed(spec):
    return 10000 * int(spec["seed"]) if seed_rule(spec["params"]) == "v1" else 0


def spec_threads(spec, threads=None, log=print):
    """NEST threads for a calibrated network: the explicit value, else the number it was calibrated
    at (spec['threads']; older runs: their params sim.threads). NEST reproduces a run only at the
    same number of threads, so a different explicit value is flagged."""
    own = int(spec.get("threads") or spec["params"]["sim"].get("threads", 32))
    if threads and int(threads) != own:
        log(f"  NOTE: {threads} NEST threads, calibrated at {own}: the counts will not reproduce the calibration's")
    return int(threads or own)


def run_network(spec, x, grids, seed, threads, chunk=300, log=print, spikes=None):
    """Counts of the network described by `spec` (calibrated.json layout) on windows x [N, 1000]:
    {group: [N, n]} for the LP groups and AP, {band: [P, N]} det counts summed over neurons for
    every weight point of grids[band] (bands missing from grids get no det: groups only). Each
    window is mirrored (1 s) for steady state. seed = base kernel seed (kernel_seed).
    spikes = population keys (a group's output layer, 'det:<band>') whose spikes are returned too,
    as a third value {key: dict(win, unit, t [ms from the window's start; < 0 in the mirror], n,
    tau [n] of the first copy)}: the recorders then start with the mirror; the simulation and the
    counts (spikes after the mirror) are unchanged."""
    sim = spec["params"]["sim"]
    det = spec["params"]["det"]
    ds = det_draw_seed(spec)
    pc, dc, spk = {}, {}, {}
    for c0 in range(0, len(x), chunk):
        xc = x[c0:c0 + chunk]
        xm = np.concatenate([xc[:, ::-1], xc], 1)
        t1 = time.time()
        net = Net(sim, xm, seed + c0, threads)
        t0 = xc.shape[1] * net.hold
        rec0 = 0.0 if spikes else t0
        for key, sp in spec["groups"].items():
            build_group(net, key, sp, [(r["r0"], r["g"]) for r in spec["relays"].get(key, [])], start=rec0)
        if "AP" in spec["groups_ap"]:
            build_group(net, "AP", spec["groups_ap"]["AP"], [], start=rec0)
        for bd in spec["bands"]:
            if bd["kind"] != "lowpass" and bd["name"] in grids:
                build_det(net, "det:" + bd["name"], bd, det, bd["exc"], bd["inh"], grids[bd["name"]], start=rec0, draw_seed=ds)
        t2 = time.time()
        net.run()
        for key in list(spec["groups"]) + list(spec["groups_ap"]):
            pc.setdefault(key, []).append(net.counts(key, t0))
        nd = int(det["n"])
        for bd in spec["bands"]:
            if bd["kind"] != "lowpass" and bd["name"] in grids:
                c = net.counts("det:" + bd["name"], t0)                     # [B, P·nd]
                dc.setdefault(bd["name"], []).append(c.reshape(len(xc), -1, nd).sum(2).T)
        for key in spikes or ():
            b, j, t = net.spikes(key)
            n = net.pops[key][2]
            e = spk.setdefault(key, dict(win=[], unit=[], t=[], n=n,
                                         tau=np.asarray(net.pops[key][0][:n].get("tau_m"), float)))
            e["win"].append(b + c0)
            e["unit"].append(j)
            e["t"].append(t - t0)
        log(f"    windows {c0}–{c0 + len(xc)}: build {t2 - t1:.0f} s, simulate {time.time() - t2:.0f} s")
    out = {k: np.vstack(v) for k, v in pc.items()}, {k: np.hstack(v) for k, v in dc.items()}
    if spikes:
        return out + ({k: dict(win=np.concatenate(e["win"]), unit=np.concatenate(e["unit"]), t=np.concatenate(e["t"]),
                               n=e["n"], tau=e["tau"]) for k, e in spk.items()},)
    return out


def family_weights(lab, fam_w):
    w = np.zeros(len(lab))
    tot = sum(fam_w.get(f, 0.0) for f in set(lab))
    for f in set(lab):
        m = lab == f
        w[m] = fam_w.get(f, 0.0) / tot / m.sum()
    return w


def select(C, p, lab, tone_f, band, cal, n_out):
    """Rule 'mix_mae' over the weight points (rows of C [P, N]) → (index, a, b, info)."""
    fam_w = cal["families"]
    w = family_weights(lab, fam_w)
    a, b = wls_rows(C.astype(float), p, w)
    ph = np.clip(a[:, None] * C + b[:, None], 0, 1)
    fams = [f for f in fam_w if (lab == f).any()]
    mae_f = np.stack([np.abs(ph[:, lab == f] - p[lab == f]).mean(1) for f in fams], 1)      # [P, F]
    wf = np.array([fam_w[f] for f in fams])
    obj = mae_f @ wf / wf.sum()
    tm = lab == cal.get("leak_family", "tones")
    if tm.any():
        core, below, above = tone_masks(tone_f[tm], band["f_lo"], band["f_hi"], cal.get("leak_oct", 1.0))
        out_m = below | above
        leak = ph[:, tm][:, out_m].max(1) if out_m.any() else np.zeros(len(C))
        level = np.median(ph[:, tm][:, core], 1) if core.any() else np.full(len(C), np.nan)
    else:
        leak, level = np.zeros(len(C)), np.full(len(C), np.nan)
    peak = C.max(1) / n_out
    leak_ok = leak <= cal.get("leak_max", 0.2)
    ok = leak_ok & (peak <= cal.get("rate_max", 400.0))
    if not ok.any():
        ok = leak_ok
    j = int(np.argmin(np.where(ok, obj, np.inf))) if ok.any() else int(np.argmin(leak))
    r_f = {f: float(pearson_rows(C[j:j + 1, lab == f].astype(float), p[lab == f])[0]) for f in fams}
    info = dict(obj_mae=float(obj[j]), tone_leak=float(leak[j]), tone_level=float(level[j]), peak_hz=float(peak[j]),
                leak_ok=bool(leak_ok.any()), **{f"mae_{f}": float(mae_f[j, i]) for i, f in enumerate(fams)},
                **{f"r_{f}": r_f[f] for f in fams})
    return j, float(a[j]), float(b[j]), info


def resolve(P, seed):
    """Group specs of the draw `seed`: population seeds + 100·seed (seed rule v0: draw d + 5's ON
    relay = draw d's OFF relay) or + 10000·seed (v1: no population shared between draws)."""
    step = 10000 if seed_rule(P) == "v1" else 100
    specs = group_specs(P)
    for sp in specs.values():
        sp["seed"] = int(sp["seed"]) + step * seed
    ap = allpass_spec(P)
    ap["seed"] = int(ap["seed"]) + step * seed
    return specs, ap


def select_readout(spec, pc, dc, p_of, lab, tf, grid, log=print):
    """Step 4 of the calibration: per band the weight point (select) and the read-out, written
    into spec['bands'] → rows of calibration.csv (and the printed table). pc / dc = group / det
    counts, p_of = {band: p}, grid = the det weight points of dc's rows."""
    P = spec["params"]
    cal = P["calibration"]
    rows = []
    for bd in spec["bands"]:
        p = p_of[bd["name"]]
        if bd["kind"] == "lowpass":
            C = pc[bd["read"]].sum(1)[None].astype(float)
            j, a, b, info = select(C, p, lab, tf, bd, cal, int(spec["groups"][bd["read"]]["n"]))
            bd.update(decode_a=a, decode_b=b)
            rows.append(dict(band=bd["name"], w_exc=None, w_inh=None, **info))
        else:
            C = dc[bd["name"]].astype(float)
            j, a, b, info = select(C, p, lab, tf, bd, cal, int(P["det"]["n"]))
            we, wi = (float(v) for v in grid[j])
            edge = [n for n, v, g in (("w_exc", we, cal["w_exc_grid"]), ("w_inh", wi, cal["w_inh_grid"]))
                    if v in (min(g), max(g))]
            bd.update(w_exc=we, w_inh=wi, tau_det=float(P["det"]["k"]) * 1000.0 / bd["f_lo"], decode_a=a, decode_b=b)
            rows.append(dict(band=bd["name"], w_exc=we, w_inh=wi, grid_edge="+".join(edge), **info))
    log(f"\n  calibration (order {P['order']}, seed {spec['seed']}) — family-weighted p̂ MAE on the calibration windows")
    fl = [k[4:] for k in rows[0] if k.startswith("mae_")]
    log("  band     w_exc/w_inh      obj    " + "  ".join(f"{f:>9s}" for f in fl) + "   leak  level  peak Hz")
    for r in rows:
        w = f"{r['w_exc']:g}/{r['w_inh']:g}" if r["w_exc"] is not None else "(LP read-out)"
        w += " EDGE" if r.get("grid_edge") else ""
        log(f"  {r['band']:7s}  {w:15s}  {r['obj_mae']:.3f}   " + "  ".join(f"{r['mae_' + f]:9.3f}" for f in fl)
            + f"   {r['tone_leak']:.2f}  {r['tone_level']:.2f}  {r['peak_hz']:.0f}"
            + ("" if r["leak_ok"] else "  (LEAK BOUND MISSED)"))
    return rows


def reselect(run_dir, overrides, out_dir, threads=None, log=print, evaluate_after=True):
    """Selection and read-out again from a run's saved counts (calibration_counts.npz), with
    overrides of the calibration protocol (e.g. 'calibration.leak_oct=1.5') — no simulation;
    the network (groups, relays, det grid) is the run's. → out_dir/calibrated.json, calibration.csv
    (+ evaluation)."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads((run_dir / "calibrated.json").read_text())
    for ov in overrides:
        key, val = parse_override(ov)
        if not key.startswith("calibration."):
            raise ValueError(f"reselect: only calibration.* can change without simulating ({key})")
        set_path(spec["params"], key, val)
    z = np.load(run_dir / "calibration_counts.npz")
    grid = z["grid"]
    if grid.tolist() != [list(g) for g in weight_grid(spec["params"]["calibration"])]:
        raise ValueError("reselect: the det weight grid cannot change (the counts are per grid point)")
    pc = {k[6:]: z[k] for k in z.files if k.startswith("group_")}
    dc = {k[4:]: z[k] for k in z.files if k.startswith("det_")}
    p_of = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
    spec["reselected_from"] = dict(run=str(run_dir), overrides=list(overrides))
    log(f"  reselect {run_dir} ({', '.join(overrides) or 'no overrides'}) → {out_dir}")
    rows = select_readout(spec, pc, dc, p_of, z["lab"], z["tone_f"], grid, log)
    (out_dir / "calibrated.json").write_text(json.dumps(spec, indent=2, default=float))
    write_csv(out_dir / "calibration.csv", rows)
    log(f"  wrote {out_dir / 'calibrated.json'}")
    if evaluate_after:
        return spec, evaluate(spec, out_dir, threads=threads, log=log)
    return spec, None


def calibrate(P, out_dir, seed=0, threads=None, log=print, evaluate_after=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    threads = int(threads or P["sim"].get("threads", 32))
    cal = P["calibration"]
    sim = P["sim"]
    boundaries = [float(b) for b in load_band_config(REPO / P["bands"])["boundaries"]]
    bands = layout(boundaries)
    specs, ap = resolve(P, seed)
    t_start = time.time()
    # 1. design frequencies
    if cal.get("fit_f", True):
        log(f"  1. design frequencies (f grid × start: {cal['f_grid']})")
        fstar, rows = fit_design_f(sim, specs, cal["f_grid"], seed, threads, log)
        write_csv(out_dir / "f_fit.csv", rows)
        for k, f in fstar.items():
            log(f"     G{k}: f {specs[k]['f']:.3g} → {f:.3g} Hz")
            specs[k]["f"] = f
    # 1 (order > 1). relays at the final f
    relays = {}
    rrows = []
    for k, sp in specs.items():
        relays[k] = calib_relays(sim, sp, seed, threads)
        for i, r in enumerate(relays[k]):
            rrows.append(dict(group=k, layer=i + 1, **r))
            log(f"     G{k} relay {i + 1}: r0 {r['r0']:.4f} g {r['g']:.4f} r² {r['r2']:.2f} u_lin {r['u_lin']:g}"
                f" comp8 {r['comp8']:.2f}, {r['rest_hz']:.1f} / {r['sig_hz']:.1f} Hz (rest / probe)")
    write_csv(out_dir / "relays.csv", rrows)
    # 2. group check
    var = {k: (sp, relays[k], float(k)) for k, sp in specs.items()}
    var["AP"] = (ap, [], 500.0)
    gm = group_probe(sim, var, seed, threads)
    grows = []
    for k, m in gm.items():
        sp_k = ap if k == "AP" else specs[k]
        grows.append(dict(group=k, f=sp_k["f"], layers=sp_k.get("layers", 1),
                          **{q: v for q, v in m.items() if not isinstance(v, (list, dict))}))
        log(f"  2. G{k}: fc½ {m['fc_half']:.2f} Hz ({m['fc_rel']:.2f}× boundary), tail 2×/4× {m['tail2']:.3f}/{m['tail4']:.4f},"
            f" law s {m['s']:.2f}, n_eff {m['n_eff']:.2f}, rest {m['rest_hz']:.1f} Hz, plateau +{m['plateau_hz']:.1f} Hz,"
            f" gauss/spiky vs sine {m.get('stat_gauss', float('nan')):.2f}/{m.get('stat_spiky', float('nan')):.2f}, snr {m['snr_q25']:.1f}")
    write_csv(out_dir / "groups.csv", grows)
    # 3. dets on the calibration windows
    fams = data.families("cal", cal, seed)
    X, lab = data.stack(fams)
    tf = data.tone_freqs(X, lab)
    log(f"  3. dets: {len(X)} windows ({', '.join(f'{f} {len(v)}' for f, v in fams.items())}),"
        f" {len(weight_grid(cal))} weight points per band")
    spec = dict(order=P["order"], seed=seed, threads=threads, params={k: v for k, v in P.items() if not k.startswith("_")},
                params_source=P.get("_source"), groups=specs, relays=relays, groups_ap={"AP": ap},
                bands=[dict(b) for b in bands])
    grid = weight_grid(cal)
    grids = {b["name"]: grid for b in bands if b["kind"] != "lowpass"}
    pc, dc = run_network(spec, X, grids, kernel_seed(spec, "cal"), threads, int(cal.get("chunk", 300)), log)
    np.savez_compressed(out_dir / "calibration_counts.npz", lab=lab, tone_f=tf, grid=np.array(grid),
                        **{f"group_{k}": v for k, v in pc.items()}, **{f"det_{k}": v for k, v in dc.items()},
                        **{f"p_{bd['name']}": data.band_p(X, bd["f_lo"], bd["f_hi"]) for bd in bands})
    # 4. selection and read-out
    p_of = {bd["name"]: data.band_p(X, bd["f_lo"], bd["f_hi"]) for bd in bands}
    rows = select_readout(spec, pc, dc, p_of, lab, tf, grid, log)
    spec["calibration_windows"] = {f: len(v) for f, v in fams.items()}
    spec["minutes"] = (time.time() - t_start) / 60
    (out_dir / "calibrated.json").write_text(json.dumps(spec, indent=2, default=float))
    write_csv(out_dir / "calibration.csv", rows)
    log(f"  wrote {out_dir / 'calibrated.json'} ({spec['minutes']:.1f} min)")
    if evaluate_after:
        return spec, evaluate(spec, out_dir, threads=threads, log=log)
    return spec, None


def evaluate(spec, out_dir, threads=None, log=print, seed_offset=0):
    """The calibrated network on every family's evaluation windows → rows (band × family);
    per window the family, mean frequency, p, counts, p̂ and group counts → out_dir/evaluation_counts.npz."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    P = spec["params"]
    threads = spec_threads(spec, threads, log)
    ev = dict(P.get("evaluation", {}))
    ev.setdefault("families", P["calibration"]["families"])
    fams = data.families("test", ev, spec["seed"] + seed_offset)
    X, lab = data.stack(fams)
    grids = {bd["name"]: [(bd["w_exc"], bd["w_inh"])] for bd in spec["bands"] if bd["kind"] != "lowpass"}
    log(f"  evaluation: {len(X)} windows ({', '.join(f'{f} {len(v)}' for f, v in fams.items())})")
    pc, dc = run_network(spec, X, grids, kernel_seed(spec, "eval"), threads, int(P["calibration"].get("chunk", 300)), log)
    rows = []
    fam_w = ev["families"]
    per_window = {}
    for bd in spec["bands"]:
        p = data.band_p(X, bd["f_lo"], bd["f_hi"])
        c = pc[bd["read"]].sum(1) if bd["kind"] == "lowpass" else dc[bd["name"]][0]
        ph = np.clip(bd["decode_a"] * c + bd["decode_b"], 0, 1)
        per_window.update({f"p_{bd['name']}": p, f"count_{bd['name']}": c, f"phat_{bd['name']}": ph})
        r = dict(band=bd["name"])
        objs, ws = [], []
        for f in fams:
            m = lab == f
            r[f"mae_{f}"] = float(np.abs(ph[m] - p[m]).mean())
            r[f"bias_{f}"] = float((ph[m] - p[m]).mean())
            r[f"r_{f}"] = float(np.corrcoef(c[m], p[m])[0, 1]) if c[m].std() > 0 and p[m].std() > 0 else float("nan")
            objs.append(r[f"mae_{f}"]); ws.append(fam_w.get(f, 1.0))
        r["obj_mae"] = float(np.dot(objs, ws) / np.sum(ws))
        rows.append(r)
    write_csv(out_dir / "evaluation.csv", rows)
    np.savez_compressed(out_dir / "evaluation_counts.npz", lab=lab, mnf=data.mean_freq(X), **per_window,
                        **{f"group_{k}": v for k, v in pc.items()})
    log(f"\n  evaluation (order {P['order']}, seed {spec['seed']}) — p̂ MAE (bias) [Pearson count vs p] per family")
    log("  band       obj   " + "".join(f"{f:>24s}" for f in fams))
    for r in rows:
        log(f"  {r['band']:7s}  {r['obj_mae']:.3f}  " + "".join(
            f"   {r['mae_' + f]:.3f} ({r['bias_' + f]:+.2f}) [{r['r_' + f]:+.2f}]" for f in fams))
    return rows
