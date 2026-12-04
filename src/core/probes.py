"""
probes.py — measurements on single parts of the circuit, used by the calibration.

calib_relays   each relay layer of a group, alone, driven directly by a probe: offset r0 and gain
               g of its read-out s = (ON − OFF spikes per neuron per ms) regressed on the probe
               filtered by the relay's membrane pole (random noise low-passed at f/4, unit RMS),
               r² of that fit, the static linear range u_lin (constant
               inputs ±u read within ±25 % of the slope at 1: largest u, in units of the probe
               scale) and the spike cost (Hz per relay neuron at rest and with the probe).
group_probe    LP groups (any number of variants, one kernel) on pure tones (1–480 Hz, RMS 1),
               an amplitude series and silence: rest rate, rate increment Δr(f), half-increment
               cutoff fc½ (the 'half' rule), tails Δr(k·fc½)/plateau at k = 2, 4, power law s
               (Δr ∝ RMS^(2s): s = 1 is a power detector), equivalent order n = N·s / s, and the
               dependence on amplitude statistics at equal power and band: stat_gauss /
               stat_spiky = rate increment on Gaussian noise / on an impulsive train relative to
               a sine (1 for a true power detector; < 1 = compressive, the ECG / EMG under-read),
               and snr_q25, the detectability of a band holding a quarter of the power.
fit_design_f   each group's design frequency so that fc½ falls on its boundary: candidates
               (multiples of the starting f) probed in one kernel, log-interpolated.
"""

import math

import numpy as np
from scipy.signal import lfilter

from src.core.common import half_cutoff, interp_log, half_tail_to_order
from .model import Net, build_group, draw, relay_spec, tau_of, _layer

U_STATIC = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8])


# ── relays ──

def calib_relays(sim, sp, seed, threads, B=16, warm=300, T=3000, tol=0.25):
    """[dict(r0, g, r2, u_lin, comp8, rest_hz, sig_hz)] per relay layer of group spec sp."""
    L = int(sp.get("layers", 1))
    if L <= 1:
        return []
    rel = relay_spec(sp)
    tau = tau_of(rel["f"])
    rng = np.random.default_rng(7000 + int(sp["seed"]))
    fp = rel["f"] / 4
    a = math.exp(-2 * math.pi * fp / 1000.0)
    u = lfilter([1 - a], [1, -a], lfilter([1 - a], [1, -a], rng.standard_normal((B, warm + T)), axis=1), axis=1)
    u = u / u[:, warm:].std(1, keepdims=True)
    consts = np.r_[0.0, U_STATIC, -U_STATIC]
    x = np.vstack([u, np.repeat(consts[:, None], warm + T, 1)])
    net = Net(sim, x, seed, threads)
    hold = net.hold
    keys = []
    for k in range(L - 1):
        pair = []
        for pol, sign, so in (("+", 1.0, 0), ("-", -1.0, 500)):
            pk = f"r{k}{pol}"
            _layer(net, pk, draw(rel, int(sp["seed"]) + 1000 * (k + 1) + so, net.noise_dt), None, sign, 0.3)
            net.record(pk, start=warm * hold)
            pair.append(pk)
        keys.append(pair)
    net.run()
    b_mean = math.exp(-1.0 / float(np.mean(draw(rel, int(sp["seed"]) + 1000, net.noise_dt)["tau_j"])))
    xf = lfilter([1 - b_mean], [1, -b_mean], u, axis=1)[:, warm:]
    out = []
    n_r = int(rel["n"])
    edges = net.res + (warm + np.arange(T + 1)) * hold
    for on, off in keys:
        s = np.zeros((net.B, T))
        cnt = 0.0
        for key, sign in ((on, 1.0), (off, -1.0)):
            b, _, t = net.spikes(key)
            h = np.zeros((net.B, T))
            m = (t > edges[0]) & (t <= edges[-1])
            bi = np.clip(np.searchsorted(edges, t[m], side="left") - 1, 0, T - 1)
            np.add.at(h, (b[m], bi), 1.0)
            s += sign * h / n_r
            cnt = cnt + h
        y = s[:B].ravel() / hold                     # spikes per neuron per ms
        X = xf.ravel()
        A = np.c_[np.ones_like(X), X]
        (r0, g), *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = float(np.corrcoef(X, y)[0, 1] ** 2) if y.std() > 0 else 0.0
        ys = (s[B:].mean(1) / hold - r0) / g if g > 0 else np.full(len(consts), np.nan)
        nU = len(U_STATIC)
        yp, yn = ys[1:1 + nU], ys[1 + nU:]
        k1 = 0.5 * (yp[2] - yn[2])
        ok = (np.abs(yp / (U_STATIC * k1) - 1) <= tol) & (np.abs(yn / (-U_STATIC * k1) - 1) <= tol) if k1 > 0 else np.zeros(nU, bool)
        u_lin = 1.0
        for uu, o in zip(U_STATIC[2:], ok[2:]):
            if not o:
                break
            u_lin = float(uu)
        rate = cnt / (2 * n_r) / (hold / 1000.0)      # Hz per relay neuron, per bin
        out.append(dict(r0=float(r0), g=float(g), r2=r2, u_lin=u_lin,
                        comp8=float(0.5 * (yp[-1] - yn[-1]) / (8 * k1)) if k1 > 0 else float("nan"),
                        rest_hz=float(rate[B].mean()), sig_hz=float(rate[:B].mean())))
        if g <= 1e-6:
            raise ValueError(f"relay layer has no linear gain (g = {g:.2e}, r² = {r2:.2f})")
    return out


# ── groups ──

def stat_band(boundary):
    """Pass band of the amplitude-statistics windows for a group: well inside its pass band."""
    return (5.0, 450.0) if boundary >= 500 else (boundary / 30.0, boundary / 3.0)


def probe_windows(seed=0, n_freq=36, n_ph=8, f_lo=1.0, f_hi=480.0, amp_f=(1.0, 2.0, 5.0, 10.0, 20.0),
                  amps=(0.25, 0.5, 1.0, 2.0, 4.0), n_amp_ph=4, n_sil=4, stat_bounds=(), n_stat=8, ns=1000):
    """Tones (RMS 1; ≥ 1 cycle per window, n_ph random phases each — the power detector is
    rectifying, so a few phases leave the low-frequency points noisy), amplitude series,
    silence, and for every boundary in stat_bounds the amplitude-statistics set: at RMS 1 in the
    same band (stat_band), a sine at the band's centre, Gaussian noise and an impulsive train
    (random-sign impulses, band_hi/5 per s but at least 3 per window, band-limited) → (W [N, ns], keys)."""
    rng = np.random.default_rng(9000 + seed)
    t = np.arange(ns) / 1000.0
    W, keys = [], []
    for f in np.geomspace(f_lo, f_hi, n_freq):
        for _ in range(n_ph):
            W.append(math.sqrt(2) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))); keys.append(("tone", float(f), 1.0))
    for f in amp_f:
        for a in amps:
            for _ in range(n_amp_ph):
                W.append(a * math.sqrt(2) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))); keys.append(("amp", float(f), a))
    for _ in range(n_sil):
        W.append(np.zeros(ns)); keys.append(("silence",))
    fq = np.fft.rfftfreq(ns, 1e-3)
    unit = lambda w: (w - w.mean()) / (w.std() + 1e-12)
    for b in stat_bounds:
        lo, hi = stat_band(b)
        mask = (fq >= lo) & (fq <= hi)
        bl = lambda w: np.fft.irfft(np.fft.rfft(w) * mask, ns)
        for _ in range(n_stat):
            W.append(unit(np.sin(2 * np.pi * math.sqrt(lo * hi) * t + rng.uniform(0, 2 * np.pi)))); keys.append(("stat", float(b), "sine"))
            W.append(unit(bl(rng.standard_normal(ns)))); keys.append(("stat", float(b), "gauss"))
            imp = np.zeros(ns)
            k = rng.choice(ns, max(3, int(round(hi / 5))), replace=False)
            imp[k] = rng.choice([-1.0, 1.0], len(k))
            W.append(unit(bl(imp))); keys.append(("stat", float(b), "spiky"))
    return np.array(W), keys


def measure_group(rate, keys, boundary, n=16):
    """rate [N] = output rate per neuron (Hz) per probe window → shape metrics. snr_q25 = how
    many standard deviations a band holding a quarter of the power (RMS 0.5) moves the group's
    1 s spike count above rest (Poisson counts of n neurons: Δr·√n / √(2·rest + Δr))."""
    sil = [i for i, k in enumerate(keys) if k[0] == "silence"]
    rest = float(rate[sil].mean())
    freqs = sorted({k[1] for k in keys if k[0] == "tone"})
    fr = np.array([rate[[i for i, k in enumerate(keys) if k[0] == "tone" and k[1] == f]].mean() for f in freqs]) - rest
    fc = half_cutoff(freqs, fr)
    plateau = float(np.mean(fr[:3]))
    tail = lambda k: interp_log(freqs, fr, k * fc) / plateau if np.isfinite(fc) and plateau > 0 else float("nan")
    t2, t4 = tail(2.0), tail(4.0)
    # power law at the highest amplitude-series frequency ≤ fc/4 (or the lowest one)
    af = sorted({k[1] for k in keys if k[0] == "amp"})
    fa = max([f for f in af if np.isfinite(fc) and f <= fc / 4] or [af[0]])
    amps = sorted({k[2] for k in keys if k[0] == "amp" and k[1] == fa})
    dr = np.array([rate[[i for i, k in enumerate(keys) if k[0] == "amp" and k[1] == fa and k[2] == a]].mean() for a in amps]) - rest
    sel = [i for i, a in enumerate(amps) if 0.5 <= a <= 2.0 and dr[i] > 0]
    s = float(np.polyfit(np.log([amps[i] for i in sel]), np.log(dr[sel]), 1)[0] / 2) if len(sel) >= 2 else float("nan")
    ns_eff = half_tail_to_order(t4, 4.0) if np.isfinite(t4) else float("nan")
    st = {kind: rate[[i for i, k in enumerate(keys) if k[0] == "stat" and k[1] == float(boundary) and k[2] == kind]]
          for kind in ("sine", "gauss", "spiky")}
    dist = {}
    if all(len(v) for v in st.values()):
        r0 = st["sine"].mean() - rest
        for kind in ("gauss", "spiky"):
            dist[f"stat_{kind}"] = float((st[kind].mean() - rest) / r0) if r0 > 0 else float("nan")
    d5 = float(dr[amps.index(0.5)]) if 0.5 in amps else float("nan")
    snr = d5 * math.sqrt(n) / math.sqrt(max(2 * rest + d5, 1e-9)) if np.isfinite(d5) and d5 > 0 else 0.0
    return dict(rest_hz=rest, plateau_hz=plateau, fc_half=fc, fc_rel=fc / boundary if np.isfinite(fc) else float("nan"),
                snr_q25=snr, **dist,
                tail2=t2, tail4=t4, s=s, n_eff=ns_eff / s if np.isfinite(s) and s > 0 else float("nan"),
                law_f=fa, dr_amp=dict(zip(amps, dr.round(2).tolist())), freqs=freqs, dr_f=fr.tolist())


def group_probe(sim, variants, seed, threads, probe_seed=0):
    """variants {name: (group spec, relay calibrations [dict], boundary)} → {name: metrics}.
    All variants in one kernel on the same probe windows (each mirrored, scored on the second
    second)."""
    W, keys = probe_windows(probe_seed, stat_bounds=sorted({float(v[2]) for v in variants.values()}))
    x = np.concatenate([W[:, ::-1], W], 1)
    net = Net(sim, x, seed, threads)
    t0 = W.shape[1] * net.hold
    for name, (sp, rg, _) in variants.items():
        build_group(net, name, sp, [(r["r0"], r["g"]) for r in rg], start=t0)
    net.run()
    out = {}
    for name, (sp, rg, boundary) in variants.items():
        c = net.counts(name, t0)
        rate = c.sum(1) / c.shape[1] / (W.shape[1] * net.hold / 1000.0)
        out[name] = measure_group(rate, keys, boundary, int(sp["n"]))
    return out


def fit_design_f(sim, specs, f_grid, seed, threads, log=print):
    """{key: f*} with fc½(f*) = boundary for every LP group spec (key = boundary in Hz), plus the
    candidate table. Candidates: f_grid × the spec's starting f."""
    variants, rgs, rows = {}, {}, []
    for key, sp in specs.items():
        for c in f_grid:
            v = dict(sp, f=float(sp["f"]) * float(c))
            try:
                rg = calib_relays(sim, v, seed, threads)
            except ValueError as e:
                log(f"  G{key} f×{c:g}: {e}")
                continue
            variants[f"{key}|{c:g}"] = (v, rg, float(key))
            rgs[f"{key}|{c:g}"] = rg
    res = group_probe(sim, variants, seed, threads)
    fstar = {}
    for key, sp in specs.items():
        pts = []
        for c in f_grid:
            m = res.get(f"{key}|{c:g}")
            if m is None:
                continue
            rows.append(dict(group=key, f_mult=c, f=float(sp["f"]) * c, fc_half=m["fc_half"], fc_rel=m["fc_rel"],
                             tail2=m["tail2"], tail4=m["tail4"], s=m["s"], rest_hz=m["rest_hz"], plateau_hz=m["plateau_hz"]))
            if np.isfinite(m["fc_half"]) and m["fc_half"] > 0:
                pts.append((float(sp["f"]) * c, m["fc_half"]))
        pts.sort()
        b = float(key)
        if len(pts) < 2:
            log(f"  G{key}: cutoff not measurable on the f grid — keeping f {sp['f']}")
            fstar[key] = float(sp["f"])
            continue
        lf = np.log([p[0] for p in pts]); lc = np.log([p[1] for p in pts])
        order = np.argsort(lc)
        if not (lc.min() <= math.log(b) <= lc.max()):
            log(f"  G{key}: boundary {b:g} Hz outside the measured cutoffs {math.exp(lc.min()):.1f}–{math.exp(lc.max()):.1f} Hz"
                " — extrapolating; widen calibration.f_grid")
        if lc.min() <= math.log(b) <= lc.max():
            fstar[key] = float(math.exp(np.interp(math.log(b), lc[order], lf[order])))
        else:
            p = np.polyfit(lc, lf, 1)
            fstar[key] = float(math.exp(np.polyval(p, math.log(b))))
    return fstar, rows
