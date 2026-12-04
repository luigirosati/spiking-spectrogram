"""
simulate.py — calibrate a network, evaluate it, select its weights again (command line).

    python -m src.simulate calibrate [--seed D] [--set key=value ...] [--out DIR]
    python -m src.simulate evaluate  --calibrated FILE.json [--set evaluation.KEY=V ...] --out DIR
    python -m src.simulate reselect  --calibrated DIR/calibrated.json --set calibration.leak_oct=1.5 --out DIR2
                                     (weights + read-out again from DIR's saved counts, then evaluate)
    python -m src.simulate probe     [--set ...]     (group shapes at the f of params.yaml)

--seed is the draw: it sets every random quantity of the network (population spreads, detector time
constants, noise seeds) and its synthetic calibration sample; the published networks are draws 0–9
calibrated with the default parameters, src/order1/params.yaml (networks/order1_draw<d>.json =
calibrated.json of --seed d; src/core/params.py for the format).
Your own windows can join the calibration or the evaluation as extra families (src/core/data.py):
    --set calibration.families.mydata=1 --set calibration.files.mydata=windows.npy
    --set evaluation.families.mytest=1 --set evaluation.files.mytest=test_windows.npy
Results go to results/order1/<tag>_s<seed>/ unless --out is given.
"""

import argparse
import json
from pathlib import Path

from src.core import calibrate as C
from src.core.params import load, order_dir, parse_override, set_path, REPO
from src.core.probes import calib_relays, group_probe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("calibrate", "evaluate", "reselect", "probe"))
    ap.add_argument("--order", type=int, default=1, help="filter order of the network (default 1)")
    ap.add_argument("--params", default="", help="parameter file (default: src/order<order>/params.yaml)")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. groups.defaults.sigma=0.25 "
                    "(repeatable; evaluate: evaluation.* only)")
    ap.add_argument("--seed", type=int, default=0, help="population draw")
    ap.add_argument("--threads", type=int, default=0, help="NEST threads (default: params sim.threads)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="")
    ap.add_argument("--calibrated", default="", help="evaluate / reselect: calibrated.json")
    ap.add_argument("--no_eval", action="store_true", help="calibrate only")
    ap.add_argument("--eval_from", default="", help="evaluate: take the evaluation block from this params.yaml "
                    "(an order number or a path) instead of the network's own — the same windows for any run")
    a = ap.parse_args()
    if a.mode == "evaluate":
        if not a.calibrated:
            ap.error("evaluate needs --calibrated")
        spec = json.loads(Path(a.calibrated).read_text())
        if a.eval_from:
            spec["params"]["evaluation"] = load(a.eval_from)["evaluation"]
            if not a.out:
                ap.error("--eval_from needs --out (it would overwrite the run's evaluation.csv)")
        for ov in a.set:
            key, val = parse_override(ov)
            if not key.startswith("evaluation."):
                ap.error(f"evaluate: only evaluation.* can change ({key})")
            set_path(spec["params"], key, val)
        if not a.out and Path(a.calibrated).name != "calibrated.json":
            ap.error("evaluate a network file: give --out")
        C.evaluate(spec, Path(a.out or Path(a.calibrated).parent), threads=a.threads or None)
        return
    if a.mode == "reselect":
        if not (a.calibrated and a.out):
            ap.error("reselect needs --calibrated and --out")
        C.reselect(Path(a.calibrated).parent, a.set, Path(a.out), threads=a.threads or None, evaluate_after=not a.no_eval)
        return
    params = a.params or str(order_dir(a.order) / "params.yaml")
    P = load(params, a.set)
    out = Path(a.out or REPO / "results" / f"order{P['order']}" / f"{a.tag}_s{a.seed}")
    threads = a.threads or P["sim"].get("threads", 32)
    print(f"order {P['order']} ({params}{'; ' + ', '.join(a.set) if a.set else ''}) → {out}")
    if a.mode == "calibrate":
        C.calibrate(P, out, seed=a.seed, threads=threads, evaluate_after=not a.no_eval)
        return
    specs, _ = C.resolve(P, a.seed)
    var = {}
    for k, sp in specs.items():
        rg = calib_relays(P["sim"], sp, a.seed, threads)
        for i, r in enumerate(rg):
            print(f"  G{k} relay {i + 1}: " + ", ".join(f"{q} {v:.4g}" for q, v in r.items()))
        var[k] = (sp, rg, float(k))
    for k, m in group_probe(P["sim"], var, a.seed, threads).items():
        print(f"  G{k}: f {specs[k]['f']:.3g} Hz, fc½ {m['fc_half']:.2f} Hz ({m['fc_rel']:.2f}× boundary), tails {m['tail2']:.3f}/{m['tail4']:.4f},"
              f" s {m['s']:.2f}, n_eff {m['n_eff']:.2f}, rest {m['rest_hz']:.1f} Hz, plateau +{m['plateau_hz']:.1f} Hz")


if __name__ == "__main__":
    main()
