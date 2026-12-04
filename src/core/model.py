"""
model.py — the spectrogram's circuits in NEST (iaf_psc_exp, 0.1 ms by default).

One NEST kernel holds B independent COPIES of a circuit, one per input window: every population
is created once as n·B neurons (copy-major), every copy has its own input generator, and
connections never cross copies. Windows are sampled at 1 kHz and HELD for input_hold_ms
(step_current_generator) whatever the integration step.

Neuron (all populations): iaf_psc_exp with C_m = 1 pF, E_L = V_reset = 0, V_th = θ = 1 mV, so a
current I [pA] held long gives V = I·τ_m [mV] — membrane values below are in θ units. Reset is
to 0.

Population spec (keys of params.yaml groups):
    f      design frequency → τ_m = 1/(2π f), spread log-normally by bspread
    mt     neuron-averaged passband peak of a unit-RMS tone, θ (sets the input gain)
    dc     resting membrane from a bias current, θ
    sigma  stationary membrane noise std, θ (Gaussian current redrawn every noise_dt_ms)
    mism   input / bias gain mismatch; gspread input gain log-uniform in [1/g, g]
LP group with layers = L (the filter order as neurons): L−1 push-pull relay layers (ON driven by
+u, OFF by −u, both in the relay regime `relay`), then the output layer in the group's regime.
Layer k+1 reads relay k as u = (s − r0)/g, s = (ON − OFF spikes) per neuron per ms, through
exponential synapses (relay.syn_tau_ms); r0 and g are measured in-circuit (probes.calib_relays).
Det of a band: n LIF, τ_det = k/f_lo (spread bspread), exc from the upper group's output layer,
inh from the lower one, through syn_tau_ms synapses. Weights are REFERENCE weights: a
det's steady membrane is w_exc·(n_ref/n_exc)·R_exc·τ_ref − (same for inh), R
in spikes per ms summed over the source population, τ_ref = 49.5 ms (a decay factor of
0.98 per 1 ms step).
"""

import math

import numpy as np
import nest

NEURON = "iaf_psc_exp"
THETA = 1.0
TAU_W_REF = -1.0 / math.log(0.98)            # 49.5 ms: the weight rule's reference det time constant


def _quiet():
    """NEST messages: errors only (NEST 3.10: nest.verbosity; NEST 3.8: set_verbosity, deprecated in 3.10)."""
    if hasattr(nest, "VerbosityLevel"):
        nest.verbosity = nest.VerbosityLevel.ERROR
    else:
        nest.set_verbosity("M_ERROR")


def tau_of(f):
    return 1000.0 / (2 * math.pi * float(f))


def draw(sp, seed, noise_dt):
    """Per-neuron τ_m, input gain [pA per unit input], bias [pA], noise weight [pA] of one
    population (one draw; identical in every copy)."""
    n, tau = int(sp["n"]), tau_of(sp["f"])
    rng = np.random.default_rng(1000 + int(seed))
    bs, mism, gs = float(sp.get("bspread", 0)), float(sp.get("mism", 0)), float(sp.get("gspread", 1))
    tau_j = tau * np.exp(bs * rng.standard_normal(n)) if bs > 0 else np.full(n, tau)
    mis_in = 1 + mism * rng.standard_normal(n) if mism > 0 else np.ones(n)
    mis_b = 1 + mism * rng.standard_normal(n) if mism > 0 else np.ones(n)
    if gs > 1:
        mis_in = mis_in * np.exp(rng.uniform(-1, 1, n) * math.log(gs))
    dc, mt = float(sp.get("dc", 0.0)), float(sp["mt"])
    dc_mean = float(np.mean(dc * mis_b * tau_j / tau))
    G = (mt * THETA - dc_mean) / float(np.mean(math.sqrt(2) * mis_in * tau_j))
    if G <= 0:
        raise ValueError(f"mt {mt} <= resting membrane {dc_mean:.2f}")
    a = np.exp(-float(noise_dt) / tau_j)
    sig_I = float(sp.get("sigma", 0.0)) * THETA / tau_j * np.sqrt((1 + a) / (1 - a))
    return dict(n=n, tau=tau, tau_j=tau_j, gain=G * mis_in, bias=dc * THETA * mis_b / tau, sig_I=sig_I)


def relay_spec(sp):
    """The relay layers' population spec: the group's spec under its `relay` keys."""
    rel = {k: v for k, v in sp.items() if k != "relay"}
    rel.update(sp.get("relay") or {})
    return rel


class Net:
    """One NEST kernel, B copies. x: [B, T] input windows at 1 kHz (already mirrored if needed)."""

    def __init__(self, sim, x, seed, threads):
        self.res = float(sim["resolution_ms"])
        self.hold = float(sim.get("input_hold_ms", 1.0))
        self.t_ref = float(sim.get("t_ref_ms", 1.0))
        self.noise_dt = float(sim.get("noise_dt_ms", 1.0))
        nest.ResetKernel()
        _quiet()
        nest.SetKernelStatus(dict(resolution=self.res, local_num_threads=int(threads),
                                  rng_seed=int(seed) % (2 ** 30) + 1, print_time=False))
        x = np.asarray(x, float)
        self.B, self.T = x.shape
        self.duration = self.T * self.hold
        times = np.round(self.res + np.arange(self.T) * self.hold, 6).tolist()
        self.gens = nest.Create("step_current_generator", self.B,
                                params=[dict(amplitude_times=times, amplitude_values=x[b].tolist()) for b in range(self.B)])
        self.gen0 = self.gens[0].global_id
        self.noise = None
        self.pops = {}                                   # key -> (NodeCollection, first id, n per copy)
        self.recs = {}

    # ── populations and connections ──
    def add_pop(self, key, d, tau_syn, I_extra=0.0):
        n, B = int(d["n"]), self.B
        nodes = nest.Create(NEURON, n * B, params=dict(C_m=1.0, E_L=0.0, V_reset=0.0, V_th=THETA, V_m=0.0,
                                                       t_ref=self.t_ref, tau_syn_ex=float(tau_syn), tau_syn_in=float(tau_syn)))
        nodes.set(tau_m=np.tile(d["tau_j"], B).tolist(), I_e=np.tile(np.asarray(d["bias"]) + I_extra, B).tolist())
        first = nodes[0].global_id
        self.pops[key] = (nodes, first, n)
        sig = np.asarray(d.get("sig_I", 0.0)) * np.ones(n)
        if (sig > 0).any():
            if self.noise is None:
                self.noise = nest.Create("noise_generator", params=dict(mean=0.0, std=1.0, dt=self.noise_dt))
            post = first + np.arange(n * B)
            nest.Connect(np.full(n * B, self.noise[0].global_id, dtype=np.uint64), post.astype(np.uint64), "one_to_one",
                         syn_spec=dict(weight=np.tile(sig, B), delay=np.full(n * B, self.res)))
        return key

    def connect_input(self, key, w):
        """Copy b's input window → every neuron of `key` in copy b, current weight w [n]."""
        _, first, n = self.pops[key]
        pre = self.gen0 + np.repeat(np.arange(self.B), n)
        post = first + np.arange(n * self.B)
        nest.Connect(pre.astype(np.uint64), post.astype(np.uint64), "one_to_one",
                     syn_spec=dict(weight=np.tile(np.asarray(w, float), self.B), delay=np.full(n * self.B, self.res)))

    def connect_dense(self, src, tgt, w_tgt, b_chunk=64):
        """All-to-all from src to tgt inside every copy; weight per TARGET neuron w_tgt [n_tgt]."""
        _, fs, ns = self.pops[src]
        _, ft, nt = self.pops[tgt]
        w_tgt = np.asarray(w_tgt, float) * np.ones(nt)
        i = np.arange(ns)[:, None]
        j = np.arange(nt)[None, :]
        for b0 in range(0, self.B, b_chunk):
            b = np.arange(b0, min(b0 + b_chunk, self.B))[:, None, None]
            pre = (fs + b * ns + i + 0 * j).ravel()
            post = (ft + b * nt + j + 0 * i).ravel()
            w = np.broadcast_to(w_tgt[None, None, :], (len(b), ns, nt)).ravel()
            nest.Connect(pre.astype(np.uint64), post.astype(np.uint64), "one_to_one",
                         syn_spec=dict(weight=w, delay=np.full(len(w), self.res)))

    # ── recording ──
    def record(self, key, start=0.0):
        sr = nest.Create("spike_recorder", params=dict(start=float(start)))
        nest.Connect(self.pops[key][0], sr)
        self.recs[key] = sr

    def run(self):
        nest.Simulate(self.duration + 2 * self.res)

    def spikes(self, key):
        """(copy, neuron, time) of the recorded spikes of `key`."""
        ev = self.recs[key].get("events")
        _, first, n = self.pops[key]
        idx = np.asarray(ev["senders"], np.int64) - first
        return idx // n, idx % n, np.asarray(ev["times"], float)

    def counts(self, key, t0=0.0):
        """Spike counts [B, n] after t0 ms."""
        _, first, n = self.pops[key]
        b, j, t = self.spikes(key)
        m = t > t0
        return np.bincount(b[m] * n + j[m], minlength=self.B * n).reshape(self.B, n)


# ── circuits ──

def build_group(net, key, sp, rg, record_relays=False, start=0.0):
    """LP group `key` as sp['layers'] populations in series (see module doc); rg = [(r0, g), ...]
    per relay layer. Records the output layer (and the relays if asked). Returns the output key."""
    L = int(sp.get("layers", 1))
    if len(rg) < L - 1:
        raise ValueError(f"group {key}: {L} layers need {L - 1} relay calibrations, got {len(rg)}")
    rel = relay_spec(sp)
    seed = int(sp["seed"])
    syn = float((sp.get("relay") or {}).get("syn_tau_ms", 0.3))
    prev = None
    for k in range(L - 1):
        for pol, sign, so in (("+", 1.0, 0), ("-", -1.0, 500)):
            pk = f"{key}:L{k + 1}{pol}"
            _layer(net, pk, draw(rel, seed + 1000 * (k + 1) + so, net.noise_dt), prev, sign, syn)
            if record_relays:
                net.record(pk, start)
        prev = (f"{key}:L{k + 1}+", f"{key}:L{k + 1}-", int(rel["n"]), rg[k])
    _layer(net, key, draw(sp, seed, net.noise_dt), prev, 1.0, syn)
    net.record(key, start)
    return key


def _layer(net, key, d, prev, sign, syn):
    if prev is None:                                       # first layer: the input window
        net.add_pop(key, d, syn)
        net.connect_input(key, sign * d["gain"])
        return
    on, off, n_r, (r0, g) = prev                           # u = (s − r0) / g from the relay pair
    net.add_pop(key, d, syn, I_extra=-sign * d["gain"] * r0 / g)
    w = sign * d["gain"] / (g * n_r) / syn                 # one relay spike = charge gain/(g·n_r)
    net.connect_dense(on, key, w)
    net.connect_dense(off, key, -w)


def build_det(net, key, band, det, exc, inh, grid, start=0.0, draw_seed=0):
    """Det of `band` for every reference weight point in grid [(w_exc, w_inh)]: len(grid)·n
    neurons per copy (point-major). exc / inh = output population keys. draw_seed: added to the
    τ-spread seed (seed rule v1: 10000·draw; v0: 0, the same det draw for every network)."""
    tau_nom = float(det["k"]) * 1000.0 / float(band["f_lo"])
    nd, P = int(det["n"]), len(grid)
    rng = np.random.default_rng(5000 + int(band["f_lo"]) + int(draw_seed))
    bs = float(det.get("bspread", 0.0))
    tau_j = tau_nom * np.exp(bs * rng.standard_normal(nd)) if bs > 0 else np.full(nd, tau_nom)
    sig = float(det.get("sigma", 0.0))
    a = np.exp(-net.noise_dt / tau_j)
    d = dict(n=P * nd, tau_j=np.tile(tau_j, P), bias=np.zeros(P * nd),
             sig_I=np.tile(sig / tau_j * np.sqrt((1 + a) / (1 - a)), P))
    syn = float(det.get("syn_tau_ms", 1.0))
    net.add_pop(key, d, syn)
    scale = float(det.get("n_ref", 16)) * TAU_W_REF / tau_nom / syn
    ne, ni = net.pops[exc][2], net.pops[inh][2]
    we = np.repeat([g[0] for g in grid], nd) * scale / ne
    wi = np.repeat([g[1] for g in grid], nd) * scale / ni
    net.connect_dense(exc, key, we)
    net.connect_dense(inh, key, -wi)
    net.record(key, start)
    return key
