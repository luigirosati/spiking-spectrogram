"""
inference.py — run a calibrated network (networks/) on a recording and get the spike trains of all
its groups, each with its name, as numbers and as a raster plot.

Each network reads 1 s windows sampled at 1 kHz: the recording is resampled to 1 kHz and cut into
non-overlapping 1 s windows, and every window is z-scored (the network's front-end). Each window is
simulated independently, preceded by its mirror image (1 s, discarded) so that the slowest detector
starts in steady state; the spike trains of consecutive windows are therefore independent pieces.

The groups, from low to high frequency (the names follow the band edges of the network):
    LP5        low-pass group at the 5 Hz boundary: the OUTPUT of the band 0–5 Hz; inhibits BP5-20
    BP5-20     band-pass group (band detector): the OUTPUT of the band 5–20 Hz (excited by LP20, inhibited by LP5)
    LP20       low-pass group at 20 Hz: excites BP5-20, inhibits BP20-80
    BP20-80    band-pass group: the OUTPUT of the band 20–80 Hz (excited by LP80, inhibited by LP20)
    LP80       low-pass group at 80 Hz: excites BP20-80, inhibits BP80-500
    BP80-500   band-pass group: the OUTPUT of the band 80–500 Hz (excited by LP500, inhibited by LP80)
    LP500      low-pass group at the 500 Hz upper edge, i.e. all-pass: excites BP80-500
LP5, LP20 and LP80 have 32 neurons, LP500 and the band-pass groups 10. The decoded power fraction
of band k is p̂_k = clip(a_k · count_k + b_k, 0, 1), count_k = the spikes of the band's output group
in the window: the four output groups' spike trains are the spiking spectrogram.

Command line:
    python -m src.inference RECORDING [--fs 250] [--channel NAME|INDEX] [--t0 S --t1 S]
                            [--draw 0 | --network networks/order1_draw0.json] [--out DIR]
    python -m src.inference --demo                 # tones, mixtures, noise: p and p̂ per band
writes to DIR (default results/<recording>/):
    <name>_spikes.npz     per group <G> (e.g. LP5): <G>_t (s from the start of the file), <G>_neuron, <G>_window,
                          <G>_tau_ms (membrane τ of each neuron); groups, group_description, group_neurons,
                          band_output (the output group of each band); per window: window_start (s),
                          group_counts [windows, groups], p_hat, p (the window's true power fractions)
                          [windows, bands]; bands, band_edges_hz, source_file, channel, fs_in, network
    <name>_spikes.csv     one row per spike: group, neuron, window, t_s
    <name>_windows.csv    one row per window: start_s, p_hat_*, p_* (bands), count_* (groups)
    <name>_raster.png     the input and every group's raster (the first --plot_s seconds)
Recording formats: src/signals/files.py (.npy .npz .csv .txt .wav .edf, WFDB .hea).
    python -m src.inference RECORDING --fs 250 --save_windows W.npy
writes the recording's 1 s windows at 1 kHz [N, 1000] instead (a calibration family: see README).

Python:
    from src.inference import load_network, process, save, raster_plot
    net = load_network(draw=0)
    res = process(net, "recording.edf", channel="Fpz-Cz")     # res["groups"]["LP5"]["t"], …
    raster_plot(res, "raster.png")
    out = net.run(X, spikes=True)                             # windows X [N, 1000] at 1 kHz

Reproducibility: NEST reproduces spike trains only at the number of threads the network was
calibrated with (16, recorded in its file; the default here). Another --threads gives statistically
equivalent but not identical spikes. A kernel of 300 windows takes about 3 GB of memory.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.core import calibrate as C
from src.core.common import zscore
from src.core.data import band_p
from src.core.params import REPO

NETWORKS = REPO / "networks"
FS = NS = 1000
BAND_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")   # the output group of bands 0–3: slots 1–4 of a validated categorical palette
INTERNAL_COLOR = "#8a8984"                                   # groups that are not a band's output (LP20, LP80, LP500)


def list_networks(root=NETWORKS):
    """The calibrated networks → [(order, draw, path)]."""
    out = []
    for p in sorted(Path(root).glob("order*_draw*.json")):
        o, d = p.stem.split("_")
        out.append((int(o[5:]), int(d[4:]), p))
    return out


def load_network(draw=0, root=NETWORKS):
    """A calibrated network by draw (0–9): networks/order1_draw<draw>.json (136 neurons)."""
    path = Path(root) / f"order1_draw{int(draw)}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no such network (draws 0–9)")
    return Network.from_file(path)


def resample(x, fs):
    """A 1-D signal at fs → 1 kHz (scipy resample_poly at the exact rational ratio); non-finite
    samples set to 0."""
    from src.signals.synthetic import to_rate
    x = np.asarray(x, float).ravel()
    bad = ~np.isfinite(x)
    if bad.any():
        print(f"  note: {bad.sum()} non-finite samples set to 0")
        x = np.where(bad, 0.0, x)
    return to_rate(x, float(fs), FS)


def signal_windows(x, fs=FS):
    """A 1-D signal → non-overlapping 1 s windows at 1 kHz [N, 1000], z-scored (the front-end); a
    trailing partial window is dropped."""
    y = resample(x, fs)
    n = len(y) // NS
    if n == 0:
        raise ValueError(f"the signal is shorter than 1 s at {fs} Hz")
    return zscore(y[: n * NS].reshape(n, NS)).astype(float)


def group_table(spec):
    """The network's groups from low to high frequency → [dict(name, key, kind, n, band, description)]:
    key = the population in the NEST model, band = the index of the band whose output it is (or None)."""
    rng = lambda bd: f"{bd['f_lo']:g}-{bd['f_hi']:g}"
    det_name = {bd["name"]: f"BP{rng(bd)}" for bd in spec["bands"] if bd["kind"] != "lowpass"}
    name_of = lambda key: f"LP{spec['bands'][-1]['f_hi']:g}" if key == "AP" else f"LP{key}"
    rows, seen = [], set()

    def add(key):
        if key not in seen:
            seen.add(key)
            sp = spec["groups_ap"]["AP"] if key == "AP" else spec["groups"][key]
            rows.append(dict(name=name_of(key), key=key, kind="all-pass" if key == "AP" else "low-pass",
                             n=int(sp["n"]), layers=int(sp.get("layers", 1)), band=None))
    for k, bd in enumerate(spec["bands"]):
        if bd["kind"] == "lowpass":
            add(bd["read"])
            rows[-1]["band"] = k
        else:
            rows.append(dict(name=det_name[bd["name"]], key="det:" + bd["name"], kind="band-pass",
                             n=int(spec["params"]["det"]["n"]), layers=1, band=k))
            add(bd["exc"])
    for key in list(spec["groups"]) + list(spec["groups_ap"]):
        add(key)
    for r in rows:
        bd = spec["bands"][r["band"]] if r["band"] is not None else None
        if r["kind"] == "band-pass":
            d = (f"band-pass group (band detector), output of the band {bd['f_lo']:g}–{bd['f_hi']:g} Hz; excited by "
                 f"{name_of(bd['exc'])}, inhibited by {name_of(bd['inh'])}")
        else:
            d = (f"low-pass group at the {spec['bands'][-1]['f_hi']:g} Hz upper edge, i.e. all-pass" if r["key"] == "AP"
                 else f"low-pass group at the {r['key']} Hz boundary")
            if r["layers"] > 1:
                d += f" ({r['layers']} layers: the output layer)"
            if bd is not None:
                d += f"; output of the band {bd['f_lo']:g}–{bd['f_hi']:g} Hz"
            exc = [det_name[b["name"]] for b in spec["bands"] if b["kind"] != "lowpass" and b["exc"] == r["key"]]
            inh = [det_name[b["name"]] for b in spec["bands"] if b["kind"] != "lowpass" and b["inh"] == r["key"]]
            d += "".join(f"; {w} {', '.join(v)}" for w, v in (("excites", exc), ("inhibits", inh)) if v)
        r["description"] = d
    return rows


class Network:
    """One calibrated network (the contents of its JSON file)."""

    def __init__(self, spec, name=""):
        self.spec = spec
        self.name = name
        self.order, self.draw = int(spec["order"]), int(spec["seed"])
        self.bands = [bd["name"] for bd in spec["bands"]]
        self.edges = [(float(bd["f_lo"]), float(bd["f_hi"])) for bd in spec["bands"]]
        self.groups = group_table(spec)
        self.band_output = [next(g["name"] for g in self.groups if g["band"] == k) for k in range(len(self.bands))]

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        return cls(json.loads(path.read_text()), name=path.stem)

    def __repr__(self):
        return (f"Network({self.name or 'order' + str(self.order)}: order {self.order}, draw {self.draw}, "
                f"{self.neurons()} neurons, bands {', '.join(f'{lo:g}–{hi:g} Hz' for lo, hi in self.edges)})")

    def neurons(self):
        """Neurons of the network: the low-pass groups (relay layers included) and the band-pass groups."""
        n = 0
        for sp in self.spec["groups"].values():
            n += int(sp["n"]) + 2 * (int(sp.get("layers", 1)) - 1) * int(sp["relay"]["n"])
        n += sum(int(sp["n"]) for sp in self.spec["groups_ap"].values())
        return n + sum(g["n"] for g in self.groups if g["kind"] == "band-pass")

    def run(self, X, threads=None, seed=None, spikes=False, normalise=True, chunk=None, log=None):
        """Simulate windows X [N, 1000] (1 kHz) → dict with
            p_hat         [N, K] decoded power fractions
            counts        [N, K] spike counts of each band's output group per window
            p             [N, K] true power fractions of the (z-scored) windows (FFT), for comparison
            group_counts  {group: [N]} spike counts of every group per window
            spikes        (spikes=True) {group: dict(win, unit, t, tau)}: t in ms from the window's start
                          (t < 0 in the mirrored warm-up), unit = neuron index, tau = membrane τ (ms)
        threads: NEST threads (default: the calibration's, 16); seed: NEST kernel seed (default: a
        fixed seed per network); normalise: z-score every window (the network's front-end)."""
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != NS:
            raise ValueError(f"X must be [N, {NS}] windows at 1 kHz (signal_windows cuts a signal), got {X.shape}")
        if normalise:
            X = zscore(X).astype(float)
        log = log or (lambda *a, **k: None)
        spec = self.spec
        th = C.spec_threads(spec, threads, log)
        seed = C.kernel_seed(spec, "inference") if seed is None else int(seed)
        chunk = int(chunk or spec["params"]["calibration"].get("chunk", 300))
        grids = {bd["name"]: [(bd["w_exc"], bd["w_inh"])] for bd in spec["bands"] if bd["kind"] != "lowpass"}
        keys = [g["key"] for g in self.groups]
        res = C.run_network(spec, X, grids, seed, th, chunk, log, spikes=keys if spikes else None)
        pc, dc = res[:2]
        gc = {g["name"]: (dc[g["key"][4:]][0] if g["kind"] == "band-pass" else pc[g["key"]].sum(1)) for g in self.groups}
        cnt = np.stack([gc[name] for name in self.band_output], 1)
        a = np.array([bd["decode_a"] for bd in spec["bands"]])
        b = np.array([bd["decode_b"] for bd in spec["bands"]])
        out = dict(p_hat=np.clip(a * cnt + b, 0, 1), counts=cnt, group_counts=gc,
                   p=np.stack([band_p(X, lo, hi) for lo, hi in self.edges], 1))
        if spikes:
            out["spikes"] = {g["name"]: {k: res[2][g["key"]][k] for k in ("win", "unit", "t", "tau")} for g in self.groups}
        return out


def process(net, path, fs=None, channel=None, t0=0.0, t1=None, threads=None, log=print):
    """A recording through the network → dict:
        file, channel, fs_in, network, window_start [N] (s from the start of the file), bands (names),
        band_edges_hz [K, 2], band_output (the output group of each band), p_hat / p / counts [N, K],
        group_counts [N, G], signal (the segment resampled to 1 kHz),
        groups {name: dict(t [s from the start of the file], neuron, window, tau_ms [n], n, kind, band,
        description)} in order from low to high frequency: the spikes inside the windows (the warm-up
        mirror is discarded, as in the counts)."""
    from src.signals.files import load_signal
    x, fs_in, ch = load_signal(path, fs, channel)
    a = min(len(x), int(round(float(t0) * fs_in)))
    b = len(x) if t1 is None else max(a, min(len(x), int(round(float(t1) * fs_in))))
    y = resample(x[a:b], fs_in)
    n = len(y) // NS
    if n == 0:
        raise ValueError(f"{path}: less than 1 s to process ({(b - a) / fs_in:.2f} s)")
    X = zscore(y[: n * NS].reshape(n, NS)).astype(float)
    log(f"  {Path(path).name} [{ch}]: {(b - a) / fs_in:.1f} s at {fs_in:g} Hz → {n} windows of 1 s, network {net.name}")
    out = net.run(X, threads=threads, spikes=True, log=log)
    start = a / fs_in + np.arange(n, dtype=float)
    groups = {}
    for g in net.groups:
        s = out["spikes"][g["name"]]
        keep = s["t"] > 0                                     # the window itself (as the counts)
        w, u, t = s["win"][keep], s["unit"][keep], s["t"][keep]
        o = np.lexsort((t, u, w))
        groups[g["name"]] = dict(t=start[w[o]] + t[o] / 1000.0, neuron=u[o].astype(int), window=w[o].astype(int),
                                 tau_ms=np.asarray(s["tau"], float), n=g["n"], kind=g["kind"], band=g["band"],
                                 description=g["description"])
    return dict(file=str(path), channel=ch, fs_in=fs_in, network=net.name, window_start=start, bands=net.bands,
                band_edges_hz=np.array(net.edges), band_output=net.band_output, p_hat=out["p_hat"], p=out["p"],
                counts=out["counts"], group_counts=np.stack([out["group_counts"][k] for k in groups], 1),
                signal=y[: n * NS], groups=groups)


def _band_label(lo, hi):
    return f"{lo:g}-{hi:g}Hz"


def save(res, out_dir, stem):
    """The numeric outputs of process → out_dir/<stem>_spikes.npz, _spikes.csv, _windows.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G = list(res["groups"])
    arrays = dict(window_start=res["window_start"], p_hat=res["p_hat"], p=res["p"], group_counts=res["group_counts"],
                  groups=np.array(G), group_description=np.array([res["groups"][g]["description"] for g in G]),
                  group_neurons=np.array([res["groups"][g]["n"] for g in G]), band_output=np.array(res["band_output"]),
                  bands=np.array(res["bands"]), band_edges_hz=res["band_edges_hz"],
                  source_file=np.array(Path(res["file"]).name), channel=np.array(res["channel"]),
                  fs_in=np.array(res["fs_in"]), network=np.array(res["network"]))
    for g, d in res["groups"].items():
        arrays.update({f"{g}_t": d["t"], f"{g}_neuron": d["neuron"], f"{g}_window": d["window"], f"{g}_tau_ms": d["tau_ms"]})
    np.savez_compressed(out_dir / f"{stem}_spikes.npz", **arrays)
    with (out_dir / f"{stem}_spikes.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "neuron", "window", "t_s"])
        for g, d in res["groups"].items():
            for nrn, win, t in zip(d["neuron"], d["window"], d["t"]):
                w.writerow([g, nrn, win, f"{t:.4f}"])
    with (out_dir / f"{stem}_windows.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        B = [_band_label(lo, hi) for lo, hi in res["band_edges_hz"]]
        w.writerow(["window", "start_s"] + [f"p_hat_{b}" for b in B] + [f"p_{b}" for b in B] + [f"count_{g}" for g in G])
        for i, s in enumerate(res["window_start"]):
            w.writerow([i, f"{s:g}"] + [f"{v:.4f}" for v in (*res["p_hat"][i], *res["p"][i])]
                       + [int(v) for v in res["group_counts"][i]])
    return [out_dir / f"{stem}_{s}" for s in ("spikes.npz", "spikes.csv", "windows.csv")]


def raster_plot(res, path, seconds=30.0, t_from=None):
    """The input and the spike rasters of every group, highest frequency on top (as in a
    spectrogram), over `seconds` from t_from (default: the first window) → path (.png, .pdf, .svg).
    The output group of each band has its band's colour; the other groups are grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ws = res["window_start"]
    a = float(ws[0] if t_from is None else t_from)
    b = min(a + float(seconds), float(ws[-1]) + 1.0)
    G = list(res["groups"])[::-1]
    edges = res["band_edges_hz"]
    ink, muted, grid = "#2b2b2a", "#6f6e69", "#e4e3df"
    hr = [6.0] + [np.sqrt(res["groups"][g]["n"]) * 1.4 for g in G]
    fig, axs = plt.subplots(1 + len(G), 1, sharex=True, figsize=(10, 0.27 * sum(hr) + 0.6),
                            gridspec_kw=dict(height_ratios=hr, hspace=0.14))
    t = ws[0] + np.arange(len(res["signal"])) / FS
    m = (t >= a) & (t < b)
    axs[0].plot(t[m], res["signal"][m], color=muted, lw=0.6)
    axs[0].set_ylabel("input", color=ink, rotation=0, ha="right", va="center", labelpad=8)
    axs[0].set_yticks([])
    for ax, g in zip(axs[1:], G):
        d = res["groups"][g]
        out = d["band"] is not None
        color = BAND_COLORS[d["band"] % len(BAND_COLORS)] if out else INTERNAL_COLOR
        s = (d["t"] >= a) & (d["t"] < b)
        ax.scatter(d["t"][s], d["neuron"][s] + 1, marker="|", s=360 / d["n"], linewidths=0.9, color=color, rasterized=True)
        ax.set_ylim(0.3, d["n"] + 0.7)
        ax.set_yticks([1, d["n"]])
        role = (f"output {edges[d['band']][0]:g}–{edges[d['band']][1]:g} Hz" if out
                else "(all-pass)" if d["kind"] == "all-pass" else "")
        ax.set_ylabel(f"{g}\n{role}" if role else g, color=ink, rotation=0, ha="right", va="center", labelpad=8,
                      fontweight="bold" if out else "normal")
    for ax in axs:
        for w in ws[(ws > a) & (ws < b)]:
            ax.axvline(w, color=grid, lw=0.8, zorder=0)      # window boundaries: each window is simulated alone
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=muted, labelcolor=ink, labelsize=8)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(muted)
    axs[-1].set_xlabel("time from the start of the file (s)", color=ink)
    axs[-1].set_xlim(a, b)
    axs[0].set_title(f"{Path(res['file']).name} [{res['channel']}] — network {res['network']}: spikes of every group "
                     f"(neurons numbered from 1; grey lines: 1 s windows)", loc="left", fontsize=9, color=ink)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


def demo_windows():
    """Tones and two-band mixtures → (windows [N, 1000], descriptions)."""
    t = np.arange(NS) / FS
    rng = np.random.default_rng(0)
    tone = lambda f: np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    X, what = [], []
    for f in (2, 10, 40, 200):
        X.append(tone(f)); what.append(f"tone {f} Hz")
    for f1, f2, a in ((3, 12, 0.5), (10, 50, 0.5), (40, 150, 0.5), (2, 200, 0.8)):
        X.append(np.sqrt(a) * tone(f1) + np.sqrt(1 - a) * tone(f2))
        what.append(f"{f1} + {f2} Hz ({a:.0%} / {1 - a:.0%} power)")
    X.append(rng.standard_normal(NS)); what.append("white noise")
    return np.array(X), what


def _table(net, what, p_hat, p, log=print):
    K = len(net.bands)
    log("\n  " + f"{'':34s}" + "".join(f"{f'{lo:g}–{hi:g} Hz':>16s}" for lo, hi in net.edges))
    log("  " + f"{'window':34s}" + "".join(f"{'p_hat (p)':>16s}" for _ in range(K)))
    for i, w in enumerate(what):
        log("  " + f"{w[:34]:34s}" + "".join(f"{p_hat[i, k]:9.2f} ({p[i, k]:.2f})" for k in range(K)))
    log(f"\n  mean absolute error of p_hat: {np.abs(p_hat - p).mean():.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?", help="the file to process")
    ap.add_argument("--fs", type=float, default=0, help="sampling rate, Hz (needed for .npy .npz .csv .txt)")
    ap.add_argument("--channel", default=None, help="channel name or index (default: the first)")
    ap.add_argument("--t0", type=float, default=0.0, help="start of the segment to process, s")
    ap.add_argument("--t1", type=float, default=None, help="end of the segment to process, s (default: the end)")
    ap.add_argument("--draw", type=int, default=0, help="network draw 0–9 (default 0)")
    ap.add_argument("--network", default="", help="a network file instead of --draw")
    ap.add_argument("--threads", type=int, default=0, help="NEST threads (default: the calibration's, 16)")
    ap.add_argument("--out", default="", help="output folder (default results/<recording>/)")
    ap.add_argument("--plot_s", type=float, default=30.0, help="seconds shown in the raster plot (from --t0)")
    ap.add_argument("--plot_format", default="png", choices=("png", "pdf", "svg"))
    ap.add_argument("--save_windows", default="", help="only write the 1 s windows at 1 kHz [N, 1000] to this .npy")
    ap.add_argument("--demo", action="store_true", help="tones, mixtures and noise: p and p_hat per band")
    a = ap.parse_args()
    if not (a.demo or a.recording):
        ap.error("give a recording or --demo")
    if a.save_windows:
        from src.signals.files import load_signal
        x, fs_in, ch = load_signal(a.recording, a.fs or None, a.channel)
        lo = int(round(a.t0 * fs_in))
        hi = len(x) if a.t1 is None else int(round(a.t1 * fs_in))
        X = signal_windows(x[lo:hi], fs_in)
        np.save(a.save_windows, X.astype(np.float32))
        print(f"  {a.recording} [{ch}] → {a.save_windows}: {len(X)} windows of 1 s at 1 kHz")
        return
    net = Network.from_file(a.network) if a.network else load_network(a.draw)
    print(net)
    if a.demo:
        X, what = demo_windows()
        out = net.run(X, threads=a.threads or None, log=print)
        _table(net, what, out["p_hat"], out["p"])
        return
    res = process(net, a.recording, a.fs or None, a.channel, a.t0, a.t1, a.threads or None)
    stem = Path(a.recording).stem
    out_dir = Path(a.out) if a.out else REPO / "results" / stem
    files = save(res, out_dir, stem)
    files.append(raster_plot(res, out_dir / f"{stem}_raster.{a.plot_format}", a.plot_s))
    n = len(res["window_start"])
    for g, d in res["groups"].items():
        print(f"  {g:10s} {len(d['t']):7d} spikes, {len(d['t']) / n / d['n']:6.1f} Hz per neuron — {d['description']}")
    print("  mean p_hat per band: " + ", ".join(f"{lo:g}–{hi:g} Hz {v:.2f}" for (lo, hi), v in zip(net.edges, res["p_hat"].mean(0))))
    print("  wrote " + ", ".join(str(f.relative_to(REPO) if f.is_relative_to(REPO) else f) for f in files))


if __name__ == "__main__":
    main()
