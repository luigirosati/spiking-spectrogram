"""
files.py — one channel of a recording from a file, as a 1-D array with its sampling rate.

    load_signal(path, fs=None, channel=None) → (x [n] float, fs Hz, channel name)

Formats (by extension):
    .npy        a 1-D array, or a 2-D array [samples, channels] (or [channels, samples] when it has
                more columns than rows); fs must be given
    .npz        an array of the archive (channel = its key or index; default: the first array), then as .npy
    .csv, .txt  numeric columns (comma, semicolon, tab or space separated; an optional header line names
                them); channel = column name or index (default 0); fs must be given
    .wav        scipy.io.wavfile; channel = index (default 0); fs from the file
    .edf        EDF / EDF+ (16-bit); channel = label or index (default 0); fs from the header
    .hea, .dat  WFDB record (needs the `wfdb` package); channel = name or index; fs from the header
Non-finite samples are kept as NaN (inference.signal_windows sets them to 0 before the network).
"""

from pathlib import Path

import numpy as np


def _pick(names, channel, what):
    """Index of `channel` (an index or a name) among the names."""
    if channel is None:
        return 0
    if isinstance(channel, (int, np.integer)) or str(channel).lstrip("-").isdigit():
        i = int(channel)
        if not -len(names) <= i < len(names):
            raise IndexError(f"{what}: channel {i} out of range (has {len(names)}: {names})")
        return i % len(names)
    norm = lambda s: str(s).strip().rstrip(".").strip().upper()
    hits = [i for i, n in enumerate(names) if norm(n) == norm(channel)]
    if not hits:
        raise KeyError(f"{what}: no channel {channel!r} (has {names})")
    return hits[0]


def _columns(a, path):
    """A 1-D / 2-D array → [samples, channels]."""
    a = np.asarray(a, float)
    if a.ndim == 1:
        return a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 1-D or 2-D array, got shape {a.shape}")
    return a if a.shape[0] >= a.shape[1] else a.T


def read_edf(path, channel=None):
    """One channel of an EDF / EDF+ file (16-bit samples) → (x physical, fs, label)."""
    with Path(path).open("rb") as fh:
        g = fh.read(256)
        ns = int(g[252:256].decode("ascii").strip())
        s = fh.read(256 * ns)
    # per-signal fields: label 16, transducer 80, dimension 8, phys min 8, phys max 8, dig min 8,
    # dig max 8, prefiltering 80, samples per record 8, reserved 32 (each field for all signals in turn)
    widths = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
    offs = np.concatenate([[0], np.cumsum(widths)[:-1]])
    col = lambda j: [s[ns * offs[j] + k * widths[j]: ns * offs[j] + (k + 1) * widths[j]].decode("latin-1").strip()
                     for k in range(ns)]
    label, pmin, pmax, dmin, dmax, spr = col(0), col(3), col(4), col(5), col(6), [int(v) for v in col(8)]
    header_bytes, n_rec = int(g[184:192].decode("ascii").strip()), int(g[236:244].decode("ascii").strip())
    record_s = float(g[244:252].decode("ascii").strip())
    if n_rec < 0:                                        # unknown in the header: from the file size
        n_rec = (Path(path).stat().st_size - header_bytes) // (2 * sum(spr))
    i = _pick(label, channel, path)
    tot = sum(spr)
    raw = np.fromfile(path, dtype="<i2", offset=header_bytes, count=n_rec * tot)
    raw = raw[: (len(raw) // tot) * tot].reshape(-1, tot)
    d = raw[:, sum(spr[:i]):sum(spr[:i]) + spr[i]].ravel().astype(float)
    g_ = (float(pmax[i]) - float(pmin[i])) / (int(dmax[i]) - int(dmin[i]))
    return (d - int(dmin[i])) * g_ + float(pmin[i]), spr[i] / record_s, label[i].rstrip(".")


def _read_table(path):
    lines = Path(path).read_text().splitlines()
    first = next((l for l in lines if l.strip()), "")
    delim = next((d for d in (",", ";", "\t") if d in first), None)
    fields = [n.strip().strip('"') for n in (first.split(delim) if delim else first.split())]

    def number(v):
        try:
            float(v)
            return True
        except ValueError:
            return False
    header = not all(number(v) for v in fields if v)
    names = fields if header else None
    a = np.genfromtxt(path, delimiter=delim, skip_header=1 if header else 0, dtype=float)
    a = _columns(a, path)
    return a, names or [str(k) for k in range(a.shape[1])]


def load_signal(path, fs=None, channel=None):
    """One channel of a recording → (x [n] float, fs [Hz], channel name); see the module doc."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".edf":
        x, f, name = read_edf(path, channel)
        return x, float(fs or f), name
    if ext in (".hea", ".dat"):
        try:
            import wfdb
        except ImportError as e:
            raise ImportError("WFDB records need the 'wfdb' package (pip install wfdb)") from e
        rec = wfdb.rdrecord(str(path.with_suffix("")))
        i = _pick(rec.sig_name, channel, path)
        return np.asarray(rec.p_signal[:, i], float), float(fs or rec.fs), rec.sig_name[i]
    if ext == ".wav":
        from scipy.io import wavfile
        f, a = wavfile.read(path)
        a = _columns(a, path)
        i = _pick([str(k) for k in range(a.shape[1])], channel, path)
        return a[:, i], float(fs or f), str(i)
    if ext == ".npz":
        with np.load(path) as z:
            key = str(channel) if str(channel) in z.files else z.files[_pick(z.files, channel, path)]
            a, name = z[key], key
        a = _columns(a, path)
        if a.shape[1] > 1:
            raise ValueError(f"{path}: array '{key}' has {a.shape[1]} channels; save one channel per array")
        x = a[:, 0]
    elif ext == ".npy":
        a = _columns(np.load(path), path)
        i = _pick([str(k) for k in range(a.shape[1])], channel, path)
        x, name = a[:, i], str(i)
    elif ext in (".csv", ".txt", ".tsv"):
        a, names = _read_table(path)
        i = _pick(names, channel, path)
        x, name = a[:, i], names[i]
    else:
        raise ValueError(f"{path}: unsupported format {ext!r} (.npy .npz .csv .txt .tsv .wav .edf .hea)")
    if not fs:
        raise ValueError(f"{path}: give the sampling rate (fs) of a {ext} file")
    return np.asarray(x, float), float(fs), name
