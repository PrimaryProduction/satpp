"""Precompute the model runs behind the interactive pages.

Runs the PSM, CAFE, AbPM and WRM paths of `pp_models.hybrid` over a grid of
locations, surface Chl, daily PAR, mixed-layer depth and (for the PSM) P-I
parameters, and writes compact JSON files to ``docs/interactive/data``.

Run from the repository root::

    uv run python docs/scripts/make_interactive_data.py
"""
import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np

from pp_models import hybrid as H

OUT = Path(__file__).resolve().parents[1] / "interactive" / "data"

LOCATIONS = [
    dict(key="gyre", name="Subtropical gyre (25°N, late June, 26 °C)",
         lat=25.0, doy=180, sst=26.0),
    dict(key="equator", name="Equatorial (0°, March, 28 °C)",
         lat=0.0, doy=80, sst=28.0),
    dict(key="bloom", name="Subpolar spring (50°N, late May, 11 °C)",
         lat=50.0, doy=150, sst=11.0),
    dict(key="winter", name="Subpolar winter (50°N, January, 9 °C)",
         lat=50.0, doy=20, sst=9.0),
]
CHL = [0.03, 0.07, 0.15, 0.3, 0.7, 1.5, 3.0, 7.0]
PAR = [5.0, 10.0, 20.0, 30.0, 45.0, 60.0]
MLD = [10.0, 20.0, 40.0, 80.0, 200.0]
ALPHA = [0.015, 0.03, 0.06]
PBM = [2.0, 4.0, 8.0]
DEPTHS = np.arange(0.0, 200.1, 4.0)
NATIVE = dict(psm=("psm", "psm", "psm"), cafe=("cafe", "cafe", "cafe"),
              abpm=("abpm", "abpm", "abpm"), wrm=("abpm", "wrm", "wrm"))


def scen(loc, chl, par, mld=30.0, alpha_b=0.03, pbm=4.0):
    """Hybrid scenario for one grid point."""
    date = dt.date(2020, 1, 1) + dt.timedelta(days=loc["doy"] - 1)
    return H.scenario(str(date), loc["lat"], par, chl, mld, sst=loc["sst"],
                      alpha_b=alpha_b, pbm=pbm)


def r4(x):
    """Round to 4 significant figures for compact JSON (NaN becomes null)."""
    return [float(f"{v:.4g}") if np.isfinite(v) else None for v in np.asarray(x, float)]


def profile(r, key):
    """Interpolate a run's depth profile onto the output grid."""
    return r4(np.interp(DEPTHS, r["depths"], r[key]))


def summary(model, r):
    """Fields stored for every run."""
    par_day = r["E_par"].sum(axis=0) * r["dt_h"] * 3600e-6     # mol m-2 d-1
    pz = r["P_z"]
    cum = np.concatenate([[0], np.cumsum(0.5 * (pz[1:] + pz[:-1])
                                         * np.diff(r["depths"]))])
    z50 = float(np.interp(0.5 * cum[-1], cum, r["depths"]))
    d = dict(pp=float(f"{r['PP']:.4g}"), z50=round(z50, 1),
             pz=profile(r, "P_z"),
             par=r4(np.interp(DEPTHS, r["depths"], par_day)),
             chl=r4(np.interp(DEPTHS, r["depths"],
                              np.broadcast_to(r["optics"]["chl"], r["depths"].shape))))
    if model == "cafe":
        d["ek"] = profile(r, "ek_umol")
        d["fact"] = r4(np.interp(DEPTHS, r["depths"], r["optics"]["aphi_fact"]))
    if model in ("psm", "cafe", "wrm"):
        # light-limited fraction: noon P / Pmax at each depth
        k = r["P_tz"].shape[0] // 2
        pmax = np.broadcast_to(r["Pmax"], r["P_tz"].shape)[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            sat = np.asarray(r["P_tz"][k] / pmax)
        d["sat"] = r4(np.interp(DEPTHS, r["depths"], sat))
    if model == "abpm":
        # quantum yield of the AbPM physiology from the daily dose at depth
        from pp_models.models import abpm
        phi = (abpm.PHI_M * abpm.K_PHI / (abpm.K_PHI + par_day)
               * np.exp(-abpm.NU * par_day))
        d["phi"] = r4(np.interp(DEPTHS, r["depths"], phi))
    return d


def run(model, s):
    """One native run of a model."""
    o, lt, p = NATIVE[model]
    return H.run(s, optics=o, light=lt, physiology=p)


def main():
    """Write one JSON file per model plus the grid."""
    OUT.mkdir(parents=True, exist_ok=True)
    grid = dict(locations=LOCATIONS, chl=CHL, par=PAR, mld=MLD, alpha=ALPHA, pbm=PBM,
                depths=DEPTHS.tolist())
    (OUT / "grid.json").write_text(json.dumps(grid))
    for model in ("psm", "cafe", "abpm", "wrm"):
        rows = {}
        if model == "psm":
            combos = itertools.product(LOCATIONS, CHL, PAR, [None], ALPHA, PBM)
        elif model == "cafe":
            combos = itertools.product(LOCATIONS, CHL, PAR, MLD, [0.03], [4.0])
        else:
            combos = itertools.product(LOCATIONS, CHL, PAR, [None], [0.03], [4.0])
        for loc, chl, par, mld, a, b in combos:
            s = scen(loc, chl, par, 30.0 if mld is None else mld, a, b)
            key = f"{loc['key']}|{chl:g}|{par:g}"
            if model == "cafe":
                key += f"|{mld:g}"
            if model == "psm":
                key += f"|{a:g}|{b:g}"
            rows[key] = summary(model, run(model, s))
        (OUT / f"{model}.json").write_text(json.dumps(rows, separators=(",", ":")))
        print(model, len(rows))


if __name__ == "__main__":
    main()
