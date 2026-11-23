"""Precompute the euphotic depths behind the interactive euphotic-depth figure.

For every model with light at depth, finds which inputs change its euphotic depth
(surface Chl, latitude, month, daily PAR, SST, mixed-layer depth), then computes the
depth on the grid of those inputs only, with the others at their base values. Models
with identical results are merged. Writes ``docs/interactive/data/zeu.json``.

Run from the repository root::

    uv run python docs/scripts/make_zeu_data.py
"""
import itertools
import json
import warnings
from pathlib import Path

import numpy as np

from pp_models.diagnostics import model_pages as M

OUT = Path(__file__).resolve().parents[1] / "interactive" / "data" / "zeu.json"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
          "Dec"]
GRID = {
    "chl": [float(f"{v:.3g}") for v in np.logspace(-2, 1.5, 22)],
    "lat": [0.0, 15.0, 30.0, 45.0, 60.0, 75.0],
    "yd": [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349],
    "par": [5.0, 10.0, 20.0, 30.0, 45.0, 60.0],
    "sst": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0],
    "mld": [10.0, 20.0, 40.0, 80.0, 150.0, 300.0],
}
BASE = {"chl": 0.3, "lat": 45.0, "yd": 166, "par": 30.0, "sst": 15.0, "mld": 40.0}
DIMS = list(GRID)
TOL = 0.005          # relative change that counts as a dependence


def zeu(key, v):
    """Euphotic depth for one set of inputs, or None where the model fails."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = M.light_field_at(key, v["lat"], v["yd"], v["par"], v["chl"], v["sst"],
                                 v["mld"])
        z = float(f["zeu"])
        return round(z, 1) if np.isfinite(z) and z > 0 else None
    except Exception:  # noqa: BLE001 - polar night and similar edge cases
        return None


def dependences(key):
    """Find the inputs that change the euphotic depth by more than TOL."""
    deps = ["chl"]
    for d in DIMS[1:]:
        for chl in (0.05, 0.3, 3.0):
            ref = zeu(key, dict(BASE, chl=chl))
            vals = [zeu(key, dict(BASE, chl=chl, **{d: g})) for g in GRID[d]]
            vals = [x for x in vals if x is not None]
            if ref and vals and max(abs(x / ref - 1) for x in vals) > TOL:
                deps.append(d)
                break
    return deps


def main():
    """Compute and write the grid."""
    family = {k: f for f, ks in M.FAMILIES.items() for k in ks}
    merged = {}
    for key in [k for ks in M.FAMILIES.values() for k in ks]:
        if M.MODELS[key][1] is None:
            continue
        deps = dependences(key)
        values = [zeu(key, dict(BASE, **dict(zip(deps, combo))))
                  for combo in itertools.product(*(GRID[d] for d in deps))]
        sig = json.dumps([deps, values])
        if sig in merged:
            merged[sig]["names"].append(M.MODELS[key][0])
            continue
        merged[sig] = dict(names=[M.MODELS[key][0]], family=family[key], dims=deps,
                           values=values)
        print(f"{key:16s} {deps}")
    grid = dict(GRID, month=MONTHS, base=BASE, families=list(M.FAMILIES))
    OUT.write_text(json.dumps(dict(grid=grid, models=list(merged.values())),
                              separators=(",", ":")))
    print(OUT, OUT.stat().st_size // 1024, "kB,", len(merged), "rows")


if __name__ == "__main__":
    main()
