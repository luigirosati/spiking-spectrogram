"""
data.py — the signal families of the calibration objective and of the evaluation.

Every window is 1 s at 1 kHz, z-scored (the front-end). Weights and window caps per family are in
params.yaml (calibration / evaluation blocks: `families`, `windows`).

Synthetic families (src/signals/synthetic.py): tones, mix, noise, ecgsyn, emgsyn, eegsyn —
split 'cal' = one sample per draw (the seed), any other split = the fixed heldout set. The published
networks were calibrated on these only.

Your own data: any other family name is read from a file of windows given in the block's `files`,
e.g. on the command line of a calibration
    --set calibration.families.mydata=1 --set calibration.files.mydata=windows.npy
(an .npy [N, 1000] at 1 kHz — `python -m src.inference REC --save_windows windows.npy` makes one
from a recording — or an .npz with the array 'windows'). `windows.<family>` caps their number (the
first N). Keep `tones` in the calibration: the leak bound of the detectors' selection uses it.

p of a band = fraction of the window's power in [f_lo, f_hi) (FFT).
"""

from pathlib import Path

import numpy as np

from .common import zscore
from .params import REPO
from src.signals import synthetic


def band_p(X, f_lo, f_hi, fs=1000):
    P = np.abs(np.fft.rfft(X, axis=1)) ** 2
    f = np.fft.rfftfreq(X.shape[1], 1.0 / fs)
    m = (f >= f_lo) & (f < f_hi)
    return P[:, m].sum(1) / (P.sum(1) + 1e-12)


def mean_freq(X, fs=1000):
    """Mean frequency (spectral centroid, Hz) of each window: Σ f P(f) / Σ P(f) over 0 – fs/2."""
    P = np.abs(np.fft.rfft(X, axis=1)) ** 2
    f = np.fft.rfftfreq(X.shape[1], 1.0 / fs)
    return (P * f).sum(1) / (P.sum(1) + 1e-12)


def file_windows(path, n=None):
    """Windows [N, 1000] at 1 kHz from an .npy, or from an .npz (array 'windows', else the first)."""
    path = Path(path)
    path = path if path.is_absolute() or path.exists() else REPO / path
    if path.suffix == ".npz":
        with np.load(path) as z:
            W = z["windows"] if "windows" in z.files else z[z.files[0]]
    else:
        W = np.load(path)
    W = np.asarray(W, float)
    if W.ndim != 2 or W.shape[1] != 1000:
        raise ValueError(f"{path}: expected windows [N, 1000] at 1 kHz, got {W.shape}")
    return W[:n] if n else W


def families(split, cfg, seed):
    """{family: windows [N, 1000] float (z-scored)} for split 'cal' or another (evaluation). cfg =
    the params' calibration / evaluation block (`families`, `windows` caps, `files`); seed = the draw.
    A family at weight 0 with no file is skipped."""
    caps, files = cfg.get("windows", {}), cfg.get("files") or {}
    out = {}
    for fam, w in cfg["families"].items():
        if fam in synthetic.FAMILIES:
            W = synthetic.windows(fam, "cal" if split == "cal" else "test", seed, caps.get(fam))
        elif fam in files:
            W = file_windows(files[fam], caps.get(fam))
        elif not float(w):
            continue
        else:
            raise ValueError(f"signal family '{fam}': not synthetic and no file in the block's `files`")
        out[fam] = zscore(np.asarray(W, float))
    return out


def stack(fams):
    """→ (X [N, 1000], family label per window [N])."""
    names = list(fams)
    X = np.vstack([fams[f] for f in names])
    lab = np.concatenate([[f] * len(fams[f]) for f in names])
    return X, lab


def tone_freqs(X, lab):
    """Frequency of every tone window (the FFT peak), NaN elsewhere."""
    f = np.full(len(X), np.nan)
    m = lab == "tones"
    if m.any():
        f[m] = np.argmax(np.abs(np.fft.rfft(X[m], axis=1)), 1).astype(float)
    return f
