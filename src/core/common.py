"""
common.py — small shared helpers: the band layout file, the z-score front-end, rate-curve shape
metrics, the tone set and the tone masks of the calibration, vectorised fits, CSV output.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
BANDS = CONFIG_DIR / "bands.yaml"                  # the band layout: 0 / 5 / 20 / 80 / 500 Hz


def load_band_config(path):
    """Band layout from a YAML/JSON file: at least `boundaries` (K+1 edges in Hz)."""
    p = Path(path)
    if p.suffix in (".yaml", ".yml"):
        import yaml
        cfg = yaml.safe_load(p.read_text())
    elif p.suffix == ".json":
        cfg = json.loads(p.read_text())
    else:
        raise ValueError(f"unsupported config format: {p.suffix} (use .yaml or .json)")
    if "boundaries" not in cfg:
        raise ValueError(f"config '{path}' must contain a 'boundaries' list")
    return cfg


def zscore(w):
    """Each row to zero mean, unit std (the network's front-end) → float32."""
    w = w - w.mean(1, keepdims=True)
    return (w / np.maximum(w.std(1, keepdims=True), 1e-8)).astype(np.float32)


def half_cutoff(freqs, fr):
    """Frequency where the rate INCREMENT over the stopband floor falls to half its plateau value
    (plateau = mean of the 3 lowest-frequency points, floor = mean of the 3 highest),
    log-interpolated; inf if it never does. The boundary a pair of low-pass groups should share: a
    tone there gives the band below and the band above the same increment, whatever the group's
    amplitude law (rate ∝ amplitude^n)."""
    fr = np.asarray(fr, dtype=float); f = np.asarray(freqs, dtype=float)
    plateau, floor = np.nanmean(fr[:3]), np.nanmean(fr[-3:])
    if not np.isfinite(plateau) or plateau <= floor:
        return float("nan")
    target = floor + 0.5 * (plateau - floor)
    for i in range(1, len(fr)):
        if fr[i] < target:
            if fr[i - 1] <= target:
                return float(f[i - 1])
            frac = (fr[i - 1] - target) / (fr[i - 1] - fr[i] + 1e-12)
            return float(10 ** (np.log10(f[i - 1]) + frac * (np.log10(f[i]) - np.log10(f[i - 1]))))
    return float("inf")


def half_tail_to_order(tail, k):
    """Equal-pole order N whose POWER response, normalised to half power at f_c, is `tail` at
    k·f_c: (1 + k²(2^(1/N) − 1))^(−N). For a group whose rate increment ∝ power^s this returns
    N·s (the product of the filter order and the law); n = N / s. k = 4: N = 1 → 0.059,
    2 → 0.017, 3 → 0.0073."""
    if not np.isfinite(tail) or tail <= 0:
        return float("nan")
    t = lambda n: (1 + k * k * (2 ** (1 / n) - 1)) ** (-n)
    lo, hi = 0.25, 40.0
    if tail >= t(lo):
        return lo
    if tail <= t(hi):
        return float("inf")
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if t(mid) > tail: lo = mid
        else:             hi = mid
    return math.sqrt(lo * hi)


def interp_log(freqs, vals, f):
    freqs = np.asarray(freqs, float); vals = np.asarray(vals, float)
    if not np.isfinite(f) or f < freqs[0] or f > freqs[-1]:
        return float("nan")
    return float(np.interp(np.log(f), np.log(freqs), vals))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))      # union, first-seen order
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved {path}")


# ── tone filter-bank checks and vectorised fits (used by the calibration) ──

def tone_set(rng, n_phases=2, n_freq=64, f_max=450, ns=1000):
    """Unit-variance tones on integer frequencies (log-spaced 1 … f_max Hz, so every tone sits
    on one FFT bin of a 1 s window) with random phases → (windows [N, ns] float64, f [N])."""
    f = np.unique(np.round(np.geomspace(1, f_max, n_freq)).astype(int))
    t = np.arange(ns) / 1000.0
    ph = rng.uniform(0, 2 * np.pi, (len(f), n_phases))
    w = math.sqrt(2) * np.sin(2 * np.pi * f[:, None, None] * t + ph[..., None]).reshape(-1, ns)
    return w, np.repeat(f, n_phases).astype(float)


def tone_masks(f, f_lo, f_hi, leak_oct=1.0, f_max=500.0):
    """For tone frequencies f: the band's core (beyond ±½ oct inside its edges), and the tones
    more than leak_oct octaves below / above it (0 Hz and f_max are not edges)."""
    f = np.asarray(f, float)
    h, g = math.sqrt(2), 2.0 ** leak_oct
    if f_lo > 0 and f_hi < f_max:
        core = (f >= f_lo * h) & (f < f_hi / h)
    elif f_lo == 0:
        core = f < f_hi / h
    else:
        core = f >= f_lo * h
    below = f < f_lo / g if f_lo > 0 else np.zeros_like(f, bool)
    above = f > f_hi * g if f_hi < f_max else np.zeros_like(f, bool)
    return core, below, above


def pearson_rows(c, p):
    """Pearson(c[i], p) for every row of c [..., B]."""
    cz = c - c.mean(-1, keepdims=True)
    pz = p - p.mean()
    return (cz @ pz) / (np.sqrt((cz ** 2).sum(-1) * (pz ** 2).sum()) + 1e-12)


def wls_rows(c, p, w):
    """p ≈ a·c + b for every row of c [..., B] with window weights w [B] (sum 1) → (a, b)."""
    mc, mp = c @ w, p @ w
    var = (c ** 2) @ w - mc ** 2
    a = ((c * w) @ p - mc * mp) / np.maximum(var, 1e-12)
    return a, mp - a * mc
