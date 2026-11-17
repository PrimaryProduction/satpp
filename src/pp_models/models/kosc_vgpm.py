"""
Regional VGPM family for Korean waters with hourly GOCI input ("KOSC/KIOST standard
algorithm" in the catalogue).

No algorithm theoretical basis document for a KOSC GOCI or GOCI-II primary production
product could be found. What KIOST has published is a comparison of VGPM variants against
117 simulated in situ 14C profiles from the East Sea, Yellow Sea, East China Sea and Yeosu
Bay (Yoon, Park & Yoo 2012, Ocean Sci. J. 47, 473-487, doi:10.1007/s12601-012-0043-1; GOCI
version: Yoon, Yoo & Park 2012, ISRS proceedings). Its recommendation, which this module
implements, is YSVGPM for gross and Kameda & Ishizaka (2005) for net primary production.
All variants share the VGPM skeleton (Behrenfeld & Falkowski 1997):

    PP = 0.66125 P^B_opt [E0 / (E0 + 4.1)] Zeu Chl Dirr

    "ysvgpm"  P^B_opt = -0.013 SST^2 + 0.27 SST + 3        (Yoo et al. 2008; gross PP)
              fitted on 66 Yellow Sea profiles with SST < 27.2 C; Yoon et al. note it gives
              very low P^B_opt above that, so SST is clipped at 27.2 here (`clip_sst`).
    "kameda05" P^B_opt(SST, Chl) of Kameda & Ishizaka (2005)  (net PP; kameda05.py)
    "vgpm"    the original seventh-order polynomial         (net PP; vgpm.py)

    Zeu = 4.6 / K_PAR, with K_PAR from Secchi depth (1.44 / SD) or a satellite Kd; Morel &
    Berthon (1989) from Chl when no attenuation is given.

Yoon et al. found the original VGPM overestimates in Korean waters (slope 1.65 against
SIPP with NPP = 0.9 GPP), YSVGPM tracks gross PP (slope 0.96, r2 0.43) and fails in the
East Sea, and KI and the Sagami Bay variant do best for net PP. The Siswanto et al. (2006)
East China Sea and Ishizaka et al. (2007) Sagami Bay variants are not included: their
printed forms did not survive text extraction.

Geostationary use. Chl and the attenuation coefficient may be given as arrays, one value
per GOCI slot (8 for GOCI, 10 for GOCI-II). With hourly PAR as weights, the column term
is the light-weighted mean of the hourly Zeu * Chl:

    PP = 0.66125 P^B_opt [E0 / (E0 + 4.1)] Dirr * sum_h w_h Zeu_h Chl_h,  w_h = PAR_h / sum PAR_h

which reduces to the daily form for constant Chl. Without hourly PAR the slots are weighted
equally (the averaging Asaoka et al. 2020 used). This weighting is a choice made here.
Units: E0 mol photons m-2 d-1, Chl mg m-3, K m-1. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..optics.euphotic import zeu_morel_berthon1989
from . import kameda05, vgpm

YS_MAX_SST = 27.2


def pbopt_ysvgpm(sst, clip_sst=True):
    t = np.asarray(sst, float)
    if clip_sst:
        t = np.minimum(t, YS_MAX_SST)
    return -0.013 * t ** 2 + 0.27 * t + 3.0


def pbopt(sst, chl, variant="ysvgpm", clip_sst=True):
    if variant == "ysvgpm":
        return pbopt_ysvgpm(sst, clip_sst)
    if variant == "kameda05":
        return kameda05.pbopt(sst, chl)
    if variant == "vgpm":
        return vgpm.pbopt(sst)
    raise ValueError(variant)


def kosc_vgpm(PAR, chl, sst, lat, yd, variant="ysvgpm", kpar=None, sd=None, par_weights=None,
              clip_sst=True, full_output=False):
    """Daily PP [mg C m-2 d-1]. chl, kpar and sd may be per-slot arrays (NaN = cloud)."""
    c = np.atleast_1d(np.asarray(chl, float))
    if kpar is None and sd is not None:
        kpar = 1.44 / np.atleast_1d(np.asarray(sd, float))
    if kpar is None:
        zeu = zeu_morel_berthon1989(c)
    else:
        zeu = 4.6 / np.broadcast_to(np.atleast_1d(np.asarray(kpar, float)), c.shape)
    w = np.ones_like(c) if par_weights is None else np.broadcast_to(np.asarray(par_weights, float), c.shape).copy()
    ok = np.isfinite(c) & np.isfinite(zeu) & np.isfinite(w)
    if not ok.any():
        return dict(NPP=np.nan) if full_output else np.nan
    w = w[ok] / w[ok].sum()
    column = float(np.sum(w * zeu[ok] * c[ok]))
    chl_mean = float(np.sum(w * c[ok]))
    pb = float(pbopt(sst, chl_mean, variant, clip_sst))
    DL = daylength_hours(lat, yd)
    pp = 0.66125 * pb * PAR / (PAR + 4.1) * column * DL
    if not full_output:
        return float(pp)
    return dict(NPP=float(pp), pbopt=pb, zeu=zeu, column_chl=column, chl_mean=chl_mean, DL=DL,
                kind="gross" if variant == "ysvgpm" else "net")
