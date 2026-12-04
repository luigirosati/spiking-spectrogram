"""
synthetic.py — the synthetic signal families of the calibration (generator version syn-v1).

Every window: 1 s at 1 kHz, z-scored (the network's front-end). Each is generated on a support of
several seconds and cut at a random point (no circular windows); the biosignal families pass
through a simulated acquisition (native sampling rate, device filters, quantisation, mains, white
noise) and the same resampling to 1 kHz as real recordings (`to_rate`). Each window has its own
random stream, numpy SeedSequence(ENTROPY, spawn_key = (split, family, draw, index)): a window
never depends on the other families or on the window counts, and the splits never overlap. The
target p is not stored: it is always computed from the final window (data.band_p).

Families
    tones    unit-RMS tones, core.common.tone_set (49 integer frequencies 1–450 Hz × 2 phases):
             the leak anchor of the det selection (98 windows whatever n)
    mix      random spectra: band-power vector (Dirichlet(1) 50 %, 1–3 active bands 25 %, one
             dominant band ≥ 0.7 25 %), 1–3 components per active band among tone, narrow-band
             Gaussian, sloped noise, AM noise, band-limited impulse train, chirp; 20 % of windows
             with a component within ½ octave of a boundary; 1/f background in half of them
    noise    Gaussian 1/f^α noise (α 0–3), band-limited at random in half of the windows, knee in 20 %
    ecgsyn   ECGSYN (McSharry et al. 2003, IEEE TBME 50:289): phase-driven sum of five Gaussian
             waves (P, Q, R, S, T) integrated as in ecgsyn.m, widths and angles scaled with √(HR/60);
             RR with LF (0.1 Hz) and respiratory HF modulation; HR 40–180 bpm, morphology jitter,
             inverted T, wide QRS, PVCs, atrial fibrillation (irregular RR, no P, f-waves); baseline
             wander, muscle noise, motion artefacts, mains; native fs 250–1000 Hz
    emgsyn   motor-unit pool (Fuglevand et al. 1993, J Neurophysiol 70:2470): 80–200 units,
             exponential recruitment thresholds, rate coding from 8 Hz to a peak rate decreasing
             with threshold, gamma renewal discharges (CV 0.1–0.3); Hermite–Rodriguez MUAPs (Lo Conte
             et al. 1994, IEEE TBME 41:1009) with amplitudes growing along the pool; surface (MUAP
             widths 1.5–6 ms, 1–4 kHz devices) and needle (3–12 near units 0.3–2 ms over a far field
             1–5 ms, 4–10 kHz devices)
             configurations; excitation constant, ramp, sinusoidal, bursts or rest
    eegsyn   aperiodic 1/(k + f^χ) background (χ 0.5–3, knee in 40 %) + rhythms with Gaussian spectral
             peaks (specparam form, Donoghue et al. 2020, Nat Neurosci 23:1655) — delta, theta,
             alpha, beta, gamma, continuous or bursting — + transients (blinks, muscle bursts,
             spikes / sharp waves, rhythmic discharges, electrode pops); native fs 128–512 Hz

Splits: 'cal' (one sample per draw), 'test' = heldout (one fixed set: the draw is ignored),
'stress' (fixed, wider ranges). Windows are cached in data/synthetic_cache/<VERSION>-<source hash>/.

    python -m src.signals.synthetic --check [--count 40]     # sanity checks, statistics, figure
"""

import argparse
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, lfilter, fftconvolve, resample_poly

from src.core.common import zscore, tone_set

VERSION = "syn-v1"
FS = NS = 1000
ENTROPY = 20261018
SPLIT_ID = {"cal": 0, "test": 1, "heldout": 1, "stress": 2}
FAMILIES = ("tones", "mix", "noise", "ecgsyn", "emgsyn", "eegsyn")
FAM_ID = {f: i + 1 for i, f in enumerate(FAMILIES)}
GEN_BANDS = ((0.5, 5.0), (5.0, 20.0), (20.0, 80.0), (80.0, 490.0))     # where mix puts each band's power
BOUNDARIES = (5.0, 20.0, 80.0)
_SRC = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:8]
CACHE = Path(__file__).resolve().parents[2] / "data" / "synthetic_cache" / f"{VERSION}-{_SRC}"


# ── random streams, resampling, acquisition ──────────────────────────────────────────────────

def stream(split, family, draw, i):
    """The window's own generator: SeedSequence(ENTROPY, (split, family, draw, index))."""
    sid = SPLIT_ID[split]
    return np.random.default_rng(np.random.SeedSequence(ENTROPY, spawn_key=(sid, FAM_ID[family], int(draw) if sid == 0 else 0, int(i))))


def logu(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def to_rate(x, fs_in, fs_out):
    """Resample a whole signal at an exact rational ratio (resample_poly, its anti-aliasing filter)."""
    if float(fs_in) == float(fs_out):
        return np.asarray(x, float)
    r = (Fraction(fs_out).limit_denominator(100000) / Fraction(fs_in).limit_denominator(100000)).limit_denominator(100000)
    return resample_poly(np.asarray(x, float), r.numerator, r.denominator)


def crop(x, rng, margin=500):
    """A random 1 s of a 1 kHz signal, away from its ends (filter transients)."""
    s = int(rng.integers(margin, len(x) - NS - margin + 1))
    return x[s:s + NS]


def spectral_noise(rng, n, fs, psd):
    """Unit-variance Gaussian noise of n samples whose power spectrum follows psd(f)."""
    f = np.fft.rfftfreq(n, 1.0 / fs)
    Z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * np.sqrt(np.maximum(psd(f), 0.0))
    Z[0] = 0
    x = np.fft.irfft(Z, n)
    s = x.std()
    return x / s if s > 0 else x


def _sos(kind, fc, fs, order):
    return butter(order, fc, kind, fs=fs, output="sos")


def tukey_burst(t, t0, dur, edge=0.05):
    """1 inside [t0, t0 + dur] with raised-cosine edges of `edge` s."""
    e = np.clip((t - t0) / edge, 0, 1) * np.clip((t0 + dur - t) / edge, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * e)


def acquire(x, fs_gen, rng, fs_set, hp=None, lp=None, mains_p=0.5, mains_max=0.2, snr_db=(20.0, 50.0),
            notch_p=0.0, ref_rms=None):
    """A recording of the analog signal x (sampled at fs_gen): + mains (50 / 60 Hz, 3rd harmonic) +
    white noise; device low-pass (anti-alias at 0.45·fs_native, or a lower cut-off from `lp` in half
    of the cases) and high-pass (cut-off drawn from `hp`); sampling at a native rate drawn from
    fs_set; 10–16 bit quantisation; optional notch; resampling to 1 kHz. → (x at 1 kHz, meta)."""
    n = len(x)
    t = np.arange(n) / fs_gen
    rms = ref_rms if ref_rms is not None else (x.std() if x.std() > 0 else 1.0)
    meta = {}
    f0 = None
    if rng.random() < mains_p:
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        a = rng.uniform(0, mains_max) * rms * np.sqrt(2)
        x = x + a * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi)) \
              + 0.3 * rng.random() * a * np.sin(2 * np.pi * 3 * f0 * t + rng.uniform(0, 2 * np.pi))
        meta["mains"] = f0
    x = x + rng.standard_normal(n) * rms * 10 ** (-rng.uniform(*snr_db) / 20)
    fs_nat = float(fs_set[int(rng.integers(len(fs_set)))])
    lp_hz = 0.45 * fs_nat
    if lp is not None and rng.random() < 0.5:
        lp_hz = min(lp_hz, rng.uniform(*lp))
    lp_hz = min(lp_hz, 0.45 * fs_gen)
    x = sosfiltfilt(_sos("low", lp_hz, fs_gen, 4), x)
    hp_hz = None
    if hp is not None:
        hp_hz = rng.uniform(*hp)
        x = sosfiltfilt(_sos("high", hp_hz, fs_gen, 2), x)
    x = to_rate(x, fs_gen, fs_nat)
    bits = int(rng.integers(10, 17))
    q = 2 * rng.uniform(1.5, 4.0) * (np.abs(x).max() + 1e-12) / 2 ** bits
    x = np.round(x / q) * q
    if f0 is not None and rng.random() < notch_p and f0 < 0.45 * fs_nat:
        b, a = iirnotch(f0, 30.0, fs=fs_nat)
        x = filtfilt(b, a, x)
        meta["notch"] = True
    meta.update(fs_native=fs_nat, lp=round(lp_hz, 1), hp=None if hp_hz is None else round(hp_hz, 2), bits=bits)
    return to_rate(x, fs_nat, FS), meta


# ── tones, mix, noise ────────────────────────────────────────────────────────────────────────

def gen_tones(split, draw):
    W, f = tone_set(stream(split, "tones", draw, 0))
    return W, [dict(f=float(v)) for v in f]


MIX_KINDS = ("tone", "narrow", "slope", "am", "impulse", "chirp")


def _component(rng, lo, hi, n, kind, fc=None):
    t = np.arange(n) / FS
    fc = logu(rng, lo, hi) if fc is None else fc
    inband = lambda f: ((f >= lo) & (f < hi)).astype(float)
    if kind == "tone":
        return np.sin(2 * np.pi * fc * t + rng.uniform(0, 2 * np.pi))
    if kind == "narrow":
        sd = logu(rng, 0.3, 5.0)
        return spectral_noise(rng, n, FS, lambda f: np.exp(-0.5 * ((f - fc) / sd) ** 2) * inband(f))
    if kind in ("slope", "am"):
        a, b = sorted((logu(rng, lo, hi), logu(rng, lo, hi)))
        if b / a < 2 ** (1 / 3):                          # at least a third of an octave
            b = min(hi, a * 2 ** (1 / 3))
            a = b / 2 ** (1 / 3)
        beta = rng.uniform(-1.0, 3.0) if kind == "slope" else 0.0
        x = spectral_noise(rng, n, FS, lambda f: np.where((f >= a) & (f < b), np.maximum(f, 0.1) ** -beta, 0.0))
        if kind == "am":
            x = x * (1 + rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * rng.uniform(0.5, 4.0) * t + rng.uniform(0, 2 * np.pi)))
        return x
    if kind == "impulse":
        k = max(1, rng.poisson(logu(rng, 1.0, 100.0) * n / FS))
        x = np.zeros(n)
        amp = rng.lognormal(0.0, 0.5, k) * (rng.choice([-1.0, 1.0], k) if rng.random() < 0.5 else 1.0)
        np.add.at(x, rng.integers(0, n, k), amp)
        Z = np.fft.rfft(x)
        Z[inband(np.fft.rfftfreq(n, 1.0 / FS)) == 0] = 0
        return np.fft.irfft(Z, n)
    if kind == "chirp":
        f1, f2, period = logu(rng, lo, hi), logu(rng, lo, hi), rng.uniform(0.5, 4.0)
        inst = f1 * (f2 / f1) ** ((t / period) % 1.0)
        return np.sin(2 * np.pi * np.cumsum(inst) / FS + rng.uniform(0, 2 * np.pi))
    raise ValueError(kind)


def gen_mix(rng, stress=False):
    n, K = 5 * FS, len(GEN_BANDS)
    u = rng.random()
    if stress:
        q = rng.dirichlet(np.full(K, 0.3))
    elif u < 0.5:
        q = rng.dirichlet(np.ones(K))
    elif u < 0.75:
        act = rng.choice(K, int(rng.integers(1, 4)), replace=False)
        q = np.zeros(K)
        q[act] = rng.dirichlet(np.ones(len(act)))
    else:
        k = int(rng.integers(K))
        q = np.zeros(K)
        q[k] = rng.uniform(0.7, 1.0)
        rest = [j for j in range(K) if j != k]
        q[rest] = rng.dirichlet(np.ones(K - 1)) * (1 - q[k])
    edge = bool(rng.random() < 0.2)
    x, comps = np.zeros(n), []
    for k, (lo, hi) in enumerate(GEN_BANDS):
        if q[k] < 1e-3:
            continue
        nc = int(rng.integers(1, 4))
        wc = rng.dirichlet(np.ones(nc))
        for c in range(nc):
            kind, fc = MIX_KINDS[int(rng.integers(len(MIX_KINDS)))], None
            bs = [b for b in (lo, hi) if b in BOUNDARIES]
            if edge and c == 0 and bs:
                b = bs[int(rng.integers(len(bs)))]
                fc = b * 2 ** (rng.uniform(0, 0.5) * (1 if b == lo else -1))
                kind = ("tone", "narrow")[int(rng.integers(2))]
            y = _component(rng, lo, hi, n, kind, fc)
            if y.std() > 0:
                x += np.sqrt(q[k] * wc[c]) * y / y.std()
            comps.append(kind)
    if rng.random() < 0.5:
        alpha, frac = rng.uniform(0.0, 2.5), rng.uniform(0.0, 0.2)
        bg = spectral_noise(rng, n, FS, lambda f: np.where(f > 0, np.maximum(f, 0.5) ** -alpha, 0.0))
        x = np.sqrt(1 - frac) * x / (x.std() + 1e-12) + np.sqrt(frac) * bg
    return crop(x, rng), dict(q=np.round(q, 4).tolist(), components=comps, edge=edge)


def gen_noise(rng, stress=False):
    n = 5 * FS
    alpha = rng.uniform(0.0, 4.0 if stress else 3.0)
    knee = logu(rng, 2.0, 50.0) if rng.random() < 0.2 else 0.0
    hp, lp = (rng.uniform(0.0, 20.0), logu(rng, 40.0, 500.0)) if rng.random() < 0.5 else (0.0, 500.0)
    psd = lambda f: np.where((f > 0) & (f >= hp) & (f <= lp), 1.0 / (knee ** alpha + np.maximum(f, 0.25) ** alpha), 0.0)
    return crop(spectral_noise(rng, n, FS, psd), rng), dict(alpha=round(alpha, 3), knee=round(knee, 2), hp=round(hp, 2), lp=round(lp, 1))


# ── ECG (ECGSYN) ─────────────────────────────────────────────────────────────────────────────

ECG_TI = np.radians([-70.0, -15.0, 0.0, 15.0, 100.0])     # ecgsyn.m defaults: P Q R S T
ECG_AI = np.array([1.2, -5.0, 30.0, -7.5, 0.75])
ECG_BI = np.array([0.25, 0.1, 0.1, 0.1, 0.4])


def gen_ecg(rng, stress=False):
    fs, T = 2000.0, 6.0
    n = int(T * fs)
    t = np.arange(n) / fs
    hr = logu(rng, 40.0, 230.0 if stress else 180.0)
    rr0 = 60.0 / hr
    hrf = np.sqrt(hr / 60.0)
    ti = ECG_TI * np.array([np.sqrt(hrf), hrf, 1.0, hrf, np.sqrt(hrf)])
    # morphology: wave amplitude (∝ a·b²) and width varied independently
    width = rng.uniform([0.7, 0.3, 0.3, 0.3, 0.7], [1.5, 1.2, 1.2, 1.2, 1.5])
    width[1:4] = width[2] * rng.uniform(0.8, 1.25, 3)               # Q, R, S widths move together
    ampl = rng.uniform([0.1, 0.5, 0.6, 0.5, 0.1], [1.0, 1.5, 1.4, 1.5, 1.0])
    bi = ECG_BI * hrf * width
    ai = ECG_AI * ampl / width ** 2
    meta = dict(hr=round(hr, 1))
    if rng.random() < 0.15:
        ai[4] *= -1.0
        meta["inverted_t"] = True
    if rng.random() < 0.15:
        bi[1:4] *= rng.uniform(1.5, 2.5)
        meta["wide_qrs"] = True
    af = bool(rng.random() < (0.2 if stress else 0.1))
    pvc_p = (0.3 if stress else 0.15) if rng.random() < (0.5 if stress else 0.3) else 0.0
    if af:
        ai[0] = 0.0
        cv = rng.uniform(0.15, 0.3)
    else:
        rrsd = 60.0 * rng.uniform(0.5, 8.0) / hr ** 2
        lfhf = rng.uniform(0.3, 3.0)
        a_lf, a_hf = rrsd * np.sqrt(2 * lfhf / (1 + lfhf)), rrsd * np.sqrt(2 / (1 + lfhf))
        f_hf, ph = rng.uniform(0.15, 0.4), rng.uniform(0, 2 * np.pi, 2)
    # beat boundaries (R at mid-beat, phase −π … π) and per-beat waves
    bounds, kinds, tb = [-rng.uniform(0.0, rr0)], [], None
    while bounds[-1] < T + 1.0:
        tb = bounds[-1]
        rr = max(0.25, rr0 * (1 + cv * rng.standard_normal())) if af else \
            rr0 + a_lf * np.sin(2 * np.pi * 0.1 * tb + ph[0]) + a_hf * np.sin(2 * np.pi * f_hf * tb + ph[1])
        if pvc_p and kinds and kinds[-1] == "N" and rng.random() < pvc_p:
            c = rng.uniform(0.5, 0.75)
            kinds += ["V"]
            bounds += [tb + c * rr]
            bounds += [bounds[-1] + (2 - c) * rr]
            kinds += ["N"]
        else:
            kinds += ["N"]
            bounds += [tb + rr]
    bounds = np.array(bounds)
    nb = len(bounds) - 1
    A = np.tile(ai, (nb, 1))
    B = np.tile(bi, (nb, 1))
    for k, kind in enumerate(kinds[:nb]):
        if kind == "V":
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            A[k] = [0.0, -rng.uniform(0.0, 3.0) * sgn, ai[2] * rng.uniform(1.0, 1.8) * sgn,
                    -rng.uniform(5.0, 15.0) * sgn, -abs(ai[4]) * rng.uniform(0.8, 2.0) * sgn]
            B[k, 1:4] = bi[1:4] * rng.uniform(2.5, 4.0)
    meta.update(af=af, pvc=int(sum(k == "V" for k in kinds)))
    k_of = np.clip(np.searchsorted(bounds, t, side="right") - 1, 0, nb - 1)
    phase = -np.pi + 2 * np.pi * (t - bounds[k_of]) / (bounds[k_of + 1] - bounds[k_of])
    d = np.angle(np.exp(1j * (phase[:, None] - ti[None, :])))
    force = -(A[k_of] * d * np.exp(-0.5 * (d / B[k_of]) ** 2)).sum(1)
    zbase = 0.005 * np.sin(2 * np.pi * rng.uniform(0.15, 0.4) * t)
    dt = 1.0 / fs
    z = lfilter([0.0, dt], [1.0, -(1.0 - dt)], force + zbase)     # ż = F − (z − z_base), Euler
    z = z - np.median(z)
    if rng.random() < 0.2:
        z = -z
        meta["flipped"] = True
    amp = np.percentile(np.abs(z), 99.5) + 1e-12
    nbw = int(rng.integers(1, 4))
    bw = amp * rng.uniform(0.0, 0.6 if stress else 0.3) * (rng.random() < 0.7)
    for _ in range(nbw):                                             # baseline wander
        z += bw / nbw * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.uniform(0, 2 * np.pi))
    if rng.random() < 0.4:                                           # muscle noise
        mus = spectral_noise(rng, n, fs, lambda f: ((f > 20) & (f < 200)).astype(float))
        z += amp * rng.uniform(0.0, 0.15 if stress else 0.05) * mus
    if rng.random() < (0.4 if stress else 0.2):                      # motion artefact bursts
        mot = spectral_noise(rng, n, fs, lambda f: ((f > 0.5) & (f < 10)).astype(float))
        env = sum(tukey_burst(t, rng.uniform(0, T), rng.uniform(0.3, 1.5), 0.1) for _ in range(int(rng.integers(1, 3))))
        z += amp * rng.uniform(0.1, 0.8 if stress else 0.5) * mot * env
        meta["motion"] = True
    if af:                                                           # fibrillatory f-waves
        ff = rng.uniform(4.0, 9.0)
        z += amp * rng.uniform(0.03, 0.15) * np.sin(2 * np.pi * ff * t + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    x, acq = acquire(z, fs, rng, (250, 256, 360, 500, 1000), hp=(0.05, 0.67), lp=(40.0, 150.0),
                     mains_p=0.5, mains_max=0.2, snr_db=(25.0, 50.0))
    meta.update(acq)
    return crop(x, rng), meta


# ── EMG (motor-unit pool) ────────────────────────────────────────────────────────────────────

def _hr_kernel(order, lam, fs):
    """Hermite–Rodriguez function of order 1 (biphasic) or 2 (triphasic), width lam (s), unit L2."""
    tt = np.arange(-int(4 * lam * fs), int(4 * lam * fs) + 1) / fs / lam
    k = (2 * tt if order == 1 else 4 * tt ** 2 - 2) * np.exp(-tt ** 2)
    return k / (np.sqrt((k ** 2).sum()) + 1e-12)


def _excitation(rng, t, emax):
    u = rng.random()
    if u < 0.05:
        return np.zeros_like(t), "rest"
    if u < 0.30:
        return np.full_like(t, rng.uniform(0.05, 1.0) * emax), "constant"
    if u < 0.50:
        a, b = rng.uniform(0.0, 0.5), rng.uniform(0.5, 1.0)
        if rng.random() < 0.5:
            a, b = b, a
        return emax * (a + (b - a) * t / t[-1]), "ramp"
    if u < 0.70:
        m = rng.uniform(0.2, 0.7)
        amp = rng.uniform(0.1, min(m, 1 - m))
        return emax * (m + amp * np.sin(2 * np.pi * rng.uniform(0.2, 2.0) * t + rng.uniform(0, 2 * np.pi))), "sine"
    env, t0 = np.zeros_like(t), rng.uniform(-0.5, 0.5)
    while t0 < t[-1]:
        dur = rng.uniform(0.1, 0.8)
        env = np.maximum(env, rng.uniform(0.2, 1.0) * tukey_burst(t, t0, dur, 0.05))
        t0 += dur + rng.uniform(0.1, 1.0)
    return emax * env, "bursts"


def gen_emg(rng, stress=False):
    needle = bool(rng.random() < 0.5)
    fs, T = (10000.0 if needle else 4000.0), 5.0
    n = int(T * fs)
    nmu = int(rng.integers(80, 201))
    rrange = rng.uniform(10.0, 60.0)
    rte = np.exp(np.log(rrange) * np.arange(1, nmu + 1) / nmu)            # recruitment thresholds
    emax = rte[-1] / rng.uniform(0.5, 0.9)
    pfr = rng.uniform(25.0, 50.0 if stress else 45.0) - 10.0 * rte / rte[-1]
    cv = rng.uniform(0.1, 0.3)
    tc = np.arange(int(T * 1000)) / 1000.0
    E, env_kind = _excitation(rng, tc, emax)
    fr = np.minimum(E[None, :] - rte[:, None] + 8.0, pfr[:, None])      # g_e = 1 Hz per unit, 8 Hz at recruitment
    fr[E[None, :] < rte[:, None]] = 0.0
    lam_op = np.cumsum(fr, 1) / 1000.0                                  # operational time per unit
    shape = 1.0 / cv ** 2
    gain = np.exp(np.log(rng.uniform(5.0, 30.0)) * np.log(rte / rte[0]) / np.log(rte[-1] / rte[0]))
    if needle:
        lam = logu(rng, 1e-3, 5e-3) * np.exp(rng.uniform(-0.35, 0.35, nmu))     # far field: wide MUAPs
        near = rng.choice(nmu, int(rng.integers(3, 13)), replace=False)
        lam[near] = logu(rng, 0.3e-3, 2e-3) * np.exp(rng.uniform(-0.35, 0.35, len(near)))
        gain[near] *= np.exp(rng.uniform(0.0, np.log(30.0), len(near)))
    else:                                                            # MUAP spectra peaking ~40–150 Hz
        lam = logu(rng, 1.5e-3, 6e-3) * np.exp(rng.uniform(-0.35, 0.35, nmu))
    w1 = rng.uniform(0, 1, nmu)
    c1 = np.cos(w1 * np.pi / 2) * rng.choice([-1.0, 1.0], nmu)
    c2 = np.sin(w1 * np.pi / 2) * rng.choice([-1.0, 1.0], nmu)
    bins = np.exp(np.linspace(np.log(0.25e-3), np.log(6e-3), 18))
    which = np.argmin(np.abs(np.log(lam[:, None] / bins[None, :])), 1)
    trains = np.zeros((len(bins), 2, n))
    n_spk = 0
    for i in range(nmu):
        if lam_op[i, -1] < 0.5:
            continue
        m = int(lam_op[i, -1]) + 3
        s = np.cumsum(rng.gamma(shape, 1.0 / shape, m)) - rng.uniform(0.0, 1.0)
        s = s[(s > 0) & (s < lam_op[i, -1])]
        if not len(s):
            continue
        idx = (np.searchsorted(lam_op[i], s) / 1000.0 * fs).astype(int)
        idx = idx[idx < n]
        n_spk += len(idx)
        np.add.at(trains[which[i], 0], idx, gain[i] * c1[i])
        np.add.at(trains[which[i], 1], idx, gain[i] * c2[i])
    x = np.zeros(n)
    for b in range(len(bins)):
        for o in (0, 1):
            if trains[b, o].any():
                x += fftconvolve(trains[b, o], _hr_kernel(o + 1, bins[b], fs), mode="same")
    meta = dict(needle=needle, units=nmu, excitation=env_kind, spikes=n_spk)
    t = np.arange(n) / fs
    ref = x.std() if x.std() > 0 else 1.0
    if not needle and rng.random() < 0.3:                               # motion artefact (< 20 Hz)
        mot = spectral_noise(rng, n, fs, lambda f: ((f > 0.5) & (f < 15)).astype(float))
        x = x + ref * rng.uniform(0.2, 1.0) * mot * tukey_burst(t, rng.uniform(0, T), rng.uniform(0.3, 2.0), 0.1)
        meta["motion"] = True
    if needle:
        y, acq = acquire(x, fs, rng, (4000, 10000), hp=(10.0, 20.0), lp=(2000.0, 5000.0),
                         mains_p=0.3, mains_max=0.2, snr_db=(20.0, 50.0), ref_rms=ref)
    else:
        y, acq = acquire(x, fs, rng, (1000, 2000, 2048, 4000), hp=(10.0, 20.0), lp=(400.0, 500.0),
                         mains_p=0.5, mains_max=0.3, snr_db=(10.0, 40.0), ref_rms=ref)
    meta.update(acq)
    return crop(y, rng), meta


# ── EEG (aperiodic + periodic, transients) ───────────────────────────────────────────────────

RHYTHMS = (("delta", 0.5, 3.0, 0.2), ("theta", 4.0, 8.0, 0.3), ("alpha", 7.0, 13.0, 0.8),
           ("beta", 13.0, 30.0, 0.5), ("gamma", 30.0, 45.0, 0.1))


def gen_eeg(rng, stress=False):
    fs, T = 1000.0, 6.0
    n = int(T * fs)
    t = np.arange(n) / fs
    f = np.fft.rfftfreq(n, 1.0 / fs)
    chi = rng.uniform(3.0, 4.0) if stress else rng.uniform(0.5, 3.0)
    knee = logu(rng, 2.0, 30.0) ** chi if rng.random() < 0.4 else 0.0
    ap = np.where(f > 0, 1.0 / (knee + np.maximum(f, 0.25) ** chi), 0.0)
    x = spectral_noise(rng, n, fs, lambda ff: ap)
    meta = dict(chi=round(chi, 3), knee=round(float(knee ** (1 / chi)) if knee else 0.0, 2), rhythms=[], transients=[])
    for name, lo, hi, prob in RHYTHMS:
        if rng.random() >= prob:
            continue
        fr, sd, h = rng.uniform(lo, hi), rng.uniform(0.5, 3.0) * (0.4 if name == "delta" else 1.0), rng.uniform(0.1, 1.5)
        bump = np.where(f > 0, np.exp(-0.5 * ((f - fr) / sd) ** 2), 0.0)
        osc = spectral_noise(rng, n, fs, lambda ff: bump)
        var = (10 ** h - 1) * np.interp(fr, f, ap) / ap.sum() * bump.sum()       # peak h log10 above the aperiodic part
        if rng.random() < 0.7:
            env, t0 = np.zeros(n), rng.uniform(-1.0, 1.0)
            while t0 < T:
                dur = rng.uniform(0.2, 2.0)
                env = np.maximum(env, tukey_burst(t, t0, dur, 0.1))
                t0 += dur + rng.uniform(0.2, 2.0)
        else:
            env = np.ones(n)
        duty = max((env ** 2).mean(), 0.05)
        x += np.sqrt(var / duty) * osc * env
        meta["rhythms"].append(name)
    sig = x.std()
    if rng.random() < (0.5 if stress else 0.2):                     # blinks
        for _ in range(int(rng.integers(1, 4))):
            x += rng.uniform(3.0, 10.0) * sig * np.exp(-0.5 * ((t - rng.uniform(0, T)) / rng.uniform(0.1, 0.25)) ** 2)
        meta["transients"].append("blink")
    if rng.random() < (0.4 if stress else 0.2):                     # muscle bursts
        mus = spectral_noise(rng, n, fs, lambda ff: ((ff > 20) & (ff < 300)).astype(float))
        x += rng.uniform(0.5, 5.0) * sig * mus * tukey_burst(t, rng.uniform(0, T), rng.uniform(0.1, 1.0), 0.05)
        meta["transients"].append("muscle")
    if rng.random() < (0.3 if stress else 0.1):                     # spikes / sharp waves + slow wave
        for _ in range(int(rng.integers(1, 6))):
            c, w = rng.uniform(0, T), rng.uniform(0.02, 0.2) / 4
            a = rng.uniform(2.0, 6.0) * sig * rng.choice([-1.0, 1.0])
            x += a * (-(t - c) / w) * np.exp(-0.5 * ((t - c) / w) ** 2) \
                 - 0.5 * a * np.exp(-0.5 * ((t - c - 0.2) / rng.uniform(0.05, 0.12)) ** 2)
        meta["transients"].append("spikes")
    if rng.random() < (0.15 if stress else 0.05):                   # rhythmic spike-and-wave
        f_sw, t0, dur = rng.uniform(2.0, 8.0), rng.uniform(0, T - 1), rng.uniform(1.0, 3.0)
        a = rng.uniform(3.0, 8.0) * sig
        for c in np.arange(t0, min(T, t0 + dur), 1.0 / f_sw):
            x += a * np.exp(-0.5 * ((t - c) / 0.01) ** 2) - 0.6 * a * np.exp(-0.5 * ((t - c - 0.4 / f_sw) / (0.15 / f_sw)) ** 2)
        meta["transients"].append("spike_wave")
    if rng.random() < (0.15 if stress else 0.05):                   # electrode pop
        c = rng.uniform(0, T)
        x += rng.uniform(2.0, 10.0) * sig * np.where(t >= c, np.exp(-(t - c) / rng.uniform(0.1, 1.0)), 0.0)
        meta["transients"].append("pop")
    y, acq = acquire(x, fs, rng, (128, 160, 200, 250, 256, 500, 512), hp=(0.1, 1.0), lp=(40.0, 100.0),
                     mains_p=0.5, mains_max=0.3, snr_db=(20.0, 40.0), notch_p=0.3, ref_rms=sig)
    meta.update(acq)
    return crop(y, rng), meta


# ── families ─────────────────────────────────────────────────────────────────────────────────

GEN = {"mix": gen_mix, "noise": gen_noise, "ecgsyn": gen_ecg, "emgsyn": gen_emg, "eegsyn": gen_eeg}
DEFAULT_N = {"tones": 98, "mix": 200, "noise": 100, "ecgsyn": 200, "emgsyn": 200, "eegsyn": 200}


def generate(family, split, draw, n):
    """→ (windows [n, NS] z-scored float32, metadata per window). tones: 98 windows whatever n."""
    if family == "tones":
        W, meta = gen_tones(split, draw)
    else:
        rows = [GEN[family](stream(split, family, draw, i), split == "stress") for i in range(n)]
        W, meta = np.stack([w for w, _ in rows]), [m for _, m in rows]
    return zscore(np.asarray(W, float)), meta


def windows(family, split, draw, n=None, cache=True, with_meta=False):
    """Cached `generate` (data/synthetic_cache/<VERSION>-<source hash>/)."""
    n = DEFAULT_N[family] if n is None else int(n)
    d = int(draw) if SPLIT_ID[split] == 0 else 0
    path = CACHE / f"{split}_{family}_d{d}_n{98 if family == 'tones' else n}.npz"
    if cache and path.exists():
        z = np.load(path)
        W, meta = z["X"], [json.loads(s) for s in z["meta"]]
    else:
        W, meta = generate(family, split, d, n)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, X=W.astype(np.float32), meta=np.array([json.dumps(m) for m in meta]))
    return (W, meta) if with_meta else W


# ── checks ───────────────────────────────────────────────────────────────────────────────────

def check(n, out_dir):
    """Sanity checks and statistics of every family (cal, draw 0) + a figure."""
    from src.core.data import band_p
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = [(0, 5), (5, 20), (20, 80), (80, 500)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"synthetic {VERSION}-{_SRC}: {n} windows per family (cal, draw 0; tones 98)")
    print(f"  {'family':8s} {'ms/win':>7s}  {'determ':>6s} {'disjoint':>8s}  " + "  ".join(f"{'p' + str(k) + ' mean [p5, p95] >.65':>26s}" for k in range(4))
          + "   kurt   centroid Hz")
    stats = {}
    for fam in FAMILIES:
        t0 = time.time()
        W, meta = generate(fam, "cal", 0, n)
        ms = 1000 * (time.time() - t0) / len(W)
        assert np.isfinite(W).all(), fam
        assert np.allclose(W.std(1), 1, atol=1e-3), fam
        P = np.stack([band_p(W, lo, hi) for lo, hi in edges], 1)
        assert P.sum(1).min() > 0.95, (fam, P.sum(1).min())        # the Nyquist bin (500 Hz) is outside the bands
        W2, _ = generate(fam, "cal", 0, min(n, 3))
        det = np.array_equal(W[:len(W2)], W2)
        Wt, _ = generate(fam, "test", 0, min(n, 3))
        hs = {hashlib.sha1(w.tobytes()).hexdigest() for w in W}
        disj = not any(hashlib.sha1(w.tobytes()).hexdigest() in hs for w in Wt) or fam == "tones"
        m4 = ((W - W.mean(1, keepdims=True)) ** 4).mean(1)
        F = np.abs(np.fft.rfft(W, axis=1)) ** 2
        F[:, 0] = 0
        fr = np.fft.rfftfreq(NS, 1.0 / FS)
        cen = np.exp((F * np.log(np.maximum(fr, 0.5))).sum(1) / F.sum(1))
        stats[fam] = dict(W=W, P=P, F=F, meta=meta)
        print(f"  {fam:8s} {ms:7.1f}  {str(det):>6s} {str(disj):>8s}  min Σp {P.sum(1).min():.3f}  " + "  ".join(
            f"{P[:, k].mean():.2f} [{np.percentile(P[:, k], 5):.2f}, {np.percentile(P[:, k], 95):.2f}] {(P[:, k] > 0.65).mean():4.0%}"
            for k in range(4)) + f"   {np.median(m4):5.1f}   {np.median(cen):6.1f}")
    # figure: per family an example window, the mean spectrum (median and 10–90 %), p per band
    fig, axs = plt.subplots(len(FAMILIES), 3, figsize=(13, 2.2 * len(FAMILIES)), gridspec_kw=dict(width_ratios=[2.2, 1.6, 1.2]))
    fr = np.fft.rfftfreq(NS, 1.0 / FS)
    for i, fam in enumerate(FAMILIES):
        s = stats[fam]
        j = 40 if fam == "tones" else 1
        axs[i, 0].plot(np.arange(NS), s["W"][j], lw=0.7, color="#2a78d6")
        axs[i, 0].set_ylabel(fam, rotation=0, ha="right", va="center", fontsize=10)
        axs[i, 0].set_xlim(0, NS)
        Fn = s["F"] / s["F"].sum(1, keepdims=True)
        axs[i, 1].fill_between(fr[1:], np.percentile(Fn[:, 1:], 10, 0) + 1e-9, np.percentile(Fn[:, 1:], 90, 0) + 1e-9, color="#2a78d6", alpha=0.2, lw=0)
        axs[i, 1].plot(fr[1:], np.median(Fn[:, 1:], 0) + 1e-9, color="#2a78d6", lw=1.2)
        axs[i, 1].set_xscale("log"); axs[i, 1].set_yscale("log"); axs[i, 1].set_ylim(1e-7, 1)
        for b in BOUNDARIES:
            axs[i, 1].axvline(b, color="#52514e", lw=0.7, ls=":")
        axs[i, 2].boxplot([s["P"][:, k] for k in range(4)], widths=0.6, showfliers=False)
        axs[i, 2].set_xticks([1, 2, 3, 4], ["b0", "b1", "b2", "b3"]); axs[i, 2].set_ylim(-0.02, 1.02)
    axs[0, 0].set_title("example window (z-scored)", loc="left", fontsize=9)
    axs[0, 1].set_title("power fraction per Hz: median, 10–90 %", loc="left", fontsize=9)
    axs[0, 2].set_title("band power fraction p", loc="left", fontsize=9)
    axs[-1, 0].set_xlabel("ms"); axs[-1, 1].set_xlabel("Hz")
    fig.tight_layout()
    path = out_dir / f"check_{VERSION}-{_SRC}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  → {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--count", type=int, default=40, help="windows per family")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "results" / "synthetic"))
    a = ap.parse_args()
    if a.check:
        check(a.count, a.out)


if __name__ == "__main__":
    main()
