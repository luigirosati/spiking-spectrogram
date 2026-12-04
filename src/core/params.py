"""
params.py — the parameter files of the three networks (src/order{1,2,3}/params.yaml).

A parameter file describes ONE network completely: simulation settings, band layout, the LP
groups (one per internal boundary) with their filter order as neuron layers and the relay regime
of those layers, the all-pass group, the dets, and the calibration protocol. Everything the
calibration measures or selects (design frequencies, relay offsets / gains, det weights,
read-out) is written to calibrated.json next to the results, never back into params.yaml: the
parameter file is the hand-set starting point.

Overrides use dotted paths into the YAML, e.g. 'groups.20.relay.mt=1.5' or
'groups.defaults.sigma=0.25'; values are parsed as YAML scalars.
"""

import copy
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent


def order_dir(order):
    return PKG / f"order{int(order)}"


def load(order_or_path, overrides=()):
    """params.yaml of an order (1, 2, 3) or of an explicit path, with dotted overrides applied."""
    s = str(order_or_path)
    path = order_dir(s) / "params.yaml" if s.isdigit() else Path(s)
    P = yaml.safe_load(path.read_text())
    for ov in overrides:
        key, val = parse_override(ov)
        set_path(P, key, val)
    P["_source"] = str(path)
    return P


def parse_override(s):
    if "=" not in s:
        raise ValueError(f"override '{s}' is not key=value")
    k, v = s.split("=", 1)
    return k.strip(), yaml.safe_load(v)


def set_path(d, path, value):
    keys = path.split(".")
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def get_path(d, path, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def group_specs(P):
    """{boundary key: fully resolved group spec}: groups.defaults ← groups.<key>; layers default to
    the network's order; the relay spec inherits the group's spreads and design frequency unless
    it sets its own."""
    g = P["groups"]
    out = {}
    for key, over in g.items():
        if key == "defaults":
            continue
        sp = _merge(g.get("defaults", {}), over)
        sp.setdefault("layers", int(P["order"]))
        rel = sp.get("relay") or {}
        for k in ("bspread", "mism", "gspread", "dc"):
            rel.setdefault(k, sp.get(k, 0.0))
        rel.setdefault("n", sp["n"])
        sp["relay"] = rel
        out[str(key)] = sp
    return out


def allpass_spec(P):
    sp = _merge(P["groups"].get("defaults", {}), P.get("allpass", {}))
    sp["layers"] = 1
    sp.pop("relay", None)
    return sp
