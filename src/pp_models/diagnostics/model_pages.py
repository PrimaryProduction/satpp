"""Standard figures that make the individual model pages comparable.

Every model page shows the same four sections, modelled on the PSM page: phytoplankton
absorption, surface light, light with depth (spectral and PAR) and production with
depth. Each figure shows the model in the three standard scenarios, with the other
models in grey behind it, on the same axes and colour scales for every model.

The scenarios are those of the regression tests and the component pages
(name, latitude, day of year, daily PAR, Chl, SST, MLD, nitrate):

    Gyre summer      25 N  day 180  PAR 45  Chl 0.07  SST 26  MLD  30  NO3  0.05
    Subpolar bloom   50 N  day 150  PAR 40  Chl 1.5   SST 11  MLD  20  NO3  8
    Subpolar winter  50 N  day  20  PAR  6  Chl 0.4   SST  9  MLD 250  NO3 12

IOPs come from Chl with the Case-1 relations of `pp_models.optics.case1`, and Kd(490)
from Chl with Morel & Maritorena (2001). The light fields are those of
`pp_models.diagnostics.light_fields`, normalised by PAR just below the surface.
The geostationary models are run in the same scenarios although their parameters are
for Korean waters, and Dierssen 2000 although its parameters are for Antarctic waters.
Eppley 1985 has no depth at all; its column total is drawn to the Morel & Berthon (1989)
euphotic depth. Column models are drawn to their integration depth: the MLD for
Howard–Yoder, the shallower of MLD and Zeu for Hill 2013, and 4.6 / K for Balch 1992,
whose model has only K. Hill 2013 has parameters for the Arctic. CbPM2 is run
without a nitracline (zno3 = 0).
"""
import datetime as dt
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ..astronomy.solar import daylength_hours, solar_cosine, solar_zenith_deg, sun_times
from ..chlorophyll.profiles import sinusodal_profile
from ..config import depths as PSM_DEPTHS
from ..light import diurnal, spectra, surface
from ..models import (
    abpm,
    arrigo08,
    arteaga16,
    asanuma,
    asaoka20,
    balch92,
    barnes14,
    belanger13,
    brewin17,
    cafe,
    cbpm,
    cbpm05,
    dierssen00,
    drpp,
    eppley85,
    fox22,
    globcolour,
    goci_abpm,
    hill13,
    hirata09,
    hirawake,
    hoepffner94,
    howard_yoder,
    kahru09,
    kameda05,
    kiefer_mitchell,
    kosc_vgpm,
    ma14,
    marra03,
    morel91,
    morel_berthon89,
    ondrusek01,
    psm,
    smyth05,
    son05,
    tripathy12,
    uitz10,
    vgpm,
    wrm,
    zoffoli18,
)
from ..optics import attenuation
from ..optics.case1 import giop_inputs
from ..optics.euphotic import zeu_morel_berthon1989
from . import light_fields

SCENARIOS = [("Gyre summer", 25.0, 180, 45.0, 0.07, 26.0, 30.0, 0.05),
             ("Subpolar bloom", 50.0, 150, 40.0, 1.5, 11.0, 20.0, 8.0),
             ("Subpolar winter", 50.0, 20, 6.0, 0.4, 9.0, 250.0, 12.0)]
FAMILIES = {
    "Chl only": ["eppley85", "hill13"],
    "Chl × P–E curve": ["psm", "vgpm", "kameda05", "kahru09", "brewin17",
                        "curran18", "tripathy12", "asanuma", "hoepffner94",
                        "dierssen00", "howard_yoder", "carr02", "balch92", "drpp",
                        "son05", "asaoka20", "kosc_vgpm"],
    "Chl × absorbed light": ["morel_berthon89", "morel91", "smyth05", "globcolour",
                             "uitz10", "belanger13"],
    "Absorption × quantum yield": ["kiefer_mitchell", "marra03", "ondrusek01", "abpm",
                                   "zoffoli18", "cafe", "wrm", "hirawake", "hirata09",
                                   "goci_abpm", "barnes14", "ma14"],
    "Carbon × growth rate": ["arrigo98", "arrigo08", "cbpm05", "cbpm2", "arteaga16",
                             "fox20", "fox22"],
}
SCENARIO_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
ZMAX = 150.0
APH_NORM = LogNorm(1e-4, 1e-1)
ED_NORM = LogNorm(1e-6, 1e-2)

# key: (label, light field, absorption, day, production)
#   light field: name of the light_fields function, or None
#   absorption:  "spectral", "km", "marra", "aph443", "surface443" or "none"
#   day:         "psm", "zenith", "sine", "goci" or "daily"
MODELS = {
    "psm": ("PSM", "psm", "spectral", "psm"),
    "morel91": ("Morel 1991", "morel91", "spectral", "sine"),
    "uitz10": ("Uitz 2010", "uitz10", "spectral", "sine"),
    "globcolour": ("CMEMS GlobColour", "globcolour_", "spectral", "sine"),
    "smyth05": ("Smyth 2005", "smyth05_", "spectral", "sine"),
    "ondrusek01": ("Ondrusek 2001", "ondrusek01", "spectral", "sine"),
    "belanger13": ("Bélanger 2013", "belanger13", "spectral", "zenith"),
    "arrigo08": ("Arrigo 2008", "arrigo08", "spectral", "zenith"),
    "arrigo98": ("Arrigo 1998", "arrigo98", "spectral", "zenith"),
    "brewin17": ("Brewin 2017", "brewin17_", "none", "sine"),
    "curran18": ("Curran 2018", "curran18_", "none", "sine"),
    "barnes14": ("Barnes 2014", "kpar_morel", "none", "daily"),
    "ma14": ("Ma 2014", "ma14_", "spectral", "daily"),
    "fox22": ("Fox 2022", "fox_", "none", "daily"),
    "fox20": ("Fox 2020", "fox_", "none", "daily"),
    "asanuma": ("Asanuma 2000", "asanuma_", "none", "sine"),
    "hoepffner94": ("Hoepffner 1994 (JRC)", "hoepffner94_", "spectral", "psm"),
    "tripathy12": ("Tripathy 2012 (VGPM-AB)", "kpar_morel", "none", "daily"),
    "wrm": ("WRMe", "wrm_", "spectral", "sine"),
    "cafe": ("CAFE", "cafe_", "spectral", "sine"),
    "abpm": ("AbPM", "abpm_", "spectral", "daily"),
    "zoffoli18": ("Zoffoli 2018", "abpm_", "spectral", "daily"),
    "goci_abpm": ("GOCI AbPM", "abpm_", "spectral", "goci"),
    "kiefer_mitchell": ("Kiefer–Mitchell", "kpar_morel", "km", "daily"),
    "marra03": ("Marra 2003", "marra", "marra", "daily"),
    "hirawake": ("Hirawake 2011", "kpar_morel", "aph443", "daily"),
    "hirata09": ("Hirata 2009", None, "surface443", "daily"),
    "vgpm": ("VGPM", "vgpm_family", "none", "daily"),
    "kameda05": ("Kameda–Ishizaka", "vgpm_family", "none", "daily"),
    "kahru09": ("Kahru 2009 (VGPM-CAL)", "vgpm_family", "none", "daily"),
    "kosc_vgpm": ("YSVGPM", "vgpm_family", "none", "daily"),
    "dierssen00": ("Dierssen 2000", "dierssen", "none", "daily"),
    "howard_yoder": ("Howard–Yoder", "nelson_smith", "none", "daily"),
    "carr02": ("Carr 2002", "nelson_smith", "none", "daily"),
    "balch92": ("Balch 1992", "balch", "none", "daily"),
    "drpp": ("DRPP", "kpar_morel", "none", "daily"),
    "son05": ("Son 2005", "kpar_morel", "none", "sine"),
    "asaoka20": ("Asaoka 2020", "kpar_morel", "none", "daily"),
    "eppley85": ("Eppley 1985", None, "none", "daily"),
    "morel_berthon89": ("Morel & Berthon 1989", "vgpm_family", "none", "daily"),
    "hill13": ("Hill 2013 (ArcPP)", "k490_zeu", "none", "daily"),
    "cbpm05": ("CbPM 2005", "k490_only", "none", "daily"),
    "cbpm2": ("CbPM2", "cbpm2", "none", "daily"),
    "arteaga16": ("Arteaga 2016", "k490_only", "none", "daily"),
}


def nitracline(no3):
    """Nitracline depth for the scenarios, for Ma et al. (2014).

    Parameters
    ----------
    no3 : float
        Surface nitrate [µM].

    Returns
    -------
    float
        0 m where surface nitrate is at least 0.5 µM (the paper's threshold), else
        100 m, a typical subtropical nitracline (an assumption of these pages).
    """
    return 0.0 if no3 >= 0.5 else 100.0


def _inputs(scenario):
    """Model inputs for one scenario.

    Parameters
    ----------
    scenario : tuple
        An entry of `SCENARIOS`.

    Returns
    -------
    dict
        ``name``, ``lat``, ``yd``, ``PAR``, ``chl``, ``sst``, ``mld``, ``no3``, the
        Case-1 IOPs, ``kd490`` and ``kpar`` [m-1].
    """
    name, lat, yd, par, chl, sst, mld, no3 = scenario
    kd = float(attenuation.kd490_morel_maritorena2001(chl))
    return dict(name=name, lat=lat, yd=yd, PAR=par, chl=chl, sst=sst, mld=mld, no3=no3,
                kd490=kd, kpar=float(attenuation.kdpar_morel2007(kd)),
                **giop_inputs(chl))


@lru_cache(maxsize=None)
def light_field(key, k):
    """Light field of a model in one scenario.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).
    k : int
        Index into `SCENARIOS`.

    Returns
    -------
    dict or None
        Output of the `pp_models.diagnostics.light_fields` function the model maps
        to, or None for a model without light at depth.
    """
    fname = MODELS[key][1]
    if fname is None:
        return None
    x = _inputs(SCENARIOS[k])
    keys = ("chl", "lat", "yd", "sst", "mld", "PAR", "kd490", "aph_443", "adg_443",
            "bbp_443", "bbp_s")
    return getattr(light_fields, fname)(**{n: x[n] for n in keys})


def light_field_at(key, lat, yd, PAR, chl, sst, mld, no3=1.0):
    """Light field of a model for arbitrary inputs.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Temperature [°C].
    mld : float
        Mixed-layer depth [m].
    no3 : float, optional
        Surface nitrate [µM]. Default 1.

    Returns
    -------
    dict or None
        As `light_field`; the Case-1 IOPs and Kd(490) are derived from `chl`.
    """
    fname = MODELS[key][1]
    if fname is None:
        return None
    x = _inputs(("", lat, yd, PAR, chl, sst, mld, no3))
    keys = ("chl", "lat", "yd", "sst", "mld", "PAR", "kd490", "aph_443", "adg_443",
            "bbp_443", "bbp_s")
    return getattr(light_fields, fname)(**{n: x[n] for n in keys})


@lru_cache(maxsize=None)
def production(key, k):
    """Daily production profile of a model in one scenario.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).
    k : int
        Index into `SCENARIOS`.

    Returns
    -------
    z : ndarray
        Depths [m].
    pp : ndarray
        Daily production [mg C m-3 d-1].
    kind : {'profile', 'column', 'surface'}
        A resolved profile, a column model drawn as a uniform layer to its euphotic
        depth, or a surface rate only.
    npp : float
        Column production [mg C m-2 d-1] (NaN for a surface rate).
    """
    x = _inputs(SCENARIOS[k])
    par, chl, sst, mld = x["PAR"], x["chl"], x["sst"], x["mld"]
    lat, yd = x["lat"], x["yd"]
    iop = {n: x[n] for n in ("aph_443", "adg_443", "bbp_443", "bbp_s")}
    kd = x["kd490"]

    def prof(z, p, npp=None):
        """Return a resolved profile, with its column integral unless given.

        Parameters
        ----------
        z, p : array_like
            Depths [m] and production [mg C m-3 d-1].
        npp : float, optional
            Column production [mg C m-2 d-1].

        Returns
        -------
        tuple
            As `production`.
        """
        z, p = np.asarray(z, float), np.asarray(p, float)
        return z, p, "profile", float(np.trapezoid(p, z) if npp is None else npp)

    def col(npp, zeu):
        """Return a column model as a uniform layer to its euphotic depth.

        Parameters
        ----------
        npp : float
            Column production [mg C m-2 d-1].
        zeu : float or array_like
            Euphotic depth [m].

        Returns
        -------
        tuple
            As `production`.
        """
        npp, zeu = float(npp), float(np.ravel(zeu)[0])
        return np.array([0.0, zeu]), np.array([npp / zeu] * 2), "column", npp

    if key == "psm":
        date = dt.datetime(2020, 1, 1, 12) + dt.timedelta(days=int(yd) - 1)
        d = psm.daily(sinusodal_profile(chl), date, lat, par, 0.03, 4.0,
                      alpha_units="umol")
        return prof(PSM_DEPTHS, d["pp_z"], d["pp"])
    if key == "morel91":
        o = morel91.morel91(par, chl, lat, yd, sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "smyth05":
        o = smyth05.smyth05(par, chl, lat, yd, sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "globcolour":
        o = globcolour.globcolour(par, chl, lat, yd, sst, mld, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "uitz10":
        o = uitz10.uitz10(par, chl, lat, yd, mld, sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "ondrusek01":
        o = ondrusek01.ondrusek01(par, chl, lat, yd, sst=sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "belanger13":
        o = belanger13.belanger13(par, chl, lat, yd, sst=sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "arrigo08":
        o = arrigo08.arrigo08(par, chl, lat, yd, sst, mld, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "arrigo98":
        o = arrigo08.arrigo98(par, chl, lat, yd, sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key in ("brewin17", "curran18"):
        o = brewin17.brewin17(par, chl, lat, yd, mld, version=key, full_output=True)
        return prof(o["z"], o["pp_z"].sum(0), o["NPP"])
    if key == "asanuma":
        o = asanuma.asanuma(par, chl, sst, lat, yd, full_output=True)
        return prof(o["z"], o["pp_z"], o["NPP"])
    if key == "hoepffner94":
        o = hoepffner94.hoepffner94(par, chl, lat, yd, full_output=True)
        return prof(o["z"], o["pp_z"], o["NPP"])
    if key == "tripathy12":
        zeu = 4.6 / x["kpar"]
        return col(tripathy12.tripathy12(par, chl, zeu), zeu)
    if key in ("fox22", "fox20"):
        b470 = iop["bbp_443"] * (443.0 / 470.0) ** iop["bbp_s"]
        o = fox22.fox22(par, chl, mld, lat, yd, b470,
                        method="var" if key == "fox22" else "mod", full_output=True)
        return prof(o["z"], o["pp_z"], o["NPP"])
    if key == "ma14":
        o = ma14.ma14(par, iop["aph_443"], kd, nitracline(x["no3"]), full_output=True)
        return prof(o["z"][o["z"] <= o["zeu"]], o["pp_z"][o["z"] <= o["zeu"]], o["NPP"])
    if key == "barnes14":
        o = barnes14.barnes14(par, float(barnes14.aph665_bricaud(chl)), x["kpar"],
                              full_output=True)
        return prof(o["z"], o["pp_z"], o["NPP"])
    if key == "kahru09":
        o = kahru09.kahru09(par, chl, sst, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "morel_berthon89":
        return col(morel_berthon89.morel_berthon89(par, chl),
                   zeu_morel_berthon1989(chl))
    if key == "wrm":
        o = wrm.wrm(par, iop["aph_443"], kd, lat, yd, full_output=True)
        return prof(o["z"], o["pp_z"] * 12000)
    if key == "cafe":
        o = cafe.cafe(par, chl, mld, lat, yd, **iop, sst=sst, full_output=True)
        return prof(o["zseq"], o["NPP_z"])
    if key == "abpm":
        o = abpm.abpm(par, **iop, lat=lat, yd=yd, sst=sst, full_output=True)
        m = o["z"] <= o["zeu"]
        return prof(o["z"][m], o["npp_z"][m])
    if key == "zoffoli18":
        o = zoffoli18.zoffoli18(par, **iop, lat=lat, yd=yd, sst=sst, full_output=True)
        m = o["z"] <= o["zeu"]
        return prof(o["z"][m], np.maximum(o["pp_z"][m], 0.0))
    if key == "goci_abpm":
        return _goci_profile(x)
    if key == "kiefer_mitchell":
        o = kiefer_mitchell.kiefer_mitchell(par, chl, kd490=kd, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "marra03":
        o = marra03.marra03(par, chl, sst, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "drpp":
        o = drpp.drpp(par, chl, sst, lat, yd, full_output=True)
        return prof(o["z"], o["pp_z"])
    if key == "son05":
        o = son05.son05(par, chl, "MYS", 5, lat, yd, kd=x["kpar"], full_output=True)
        return prof(o["z"], o["pp_z"], o["NPP"])
    if key == "hirata09":
        o = hirata09.hirata09(iop["aph_443"], full_output=True)
        return np.array([0.0]), np.array([float(o["PR"])]), "surface", np.nan
    if key == "hirawake":
        o = hirawake.hirawake(par, iop["aph_443"], lat, yd, kd490=kd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "vgpm":
        o = vgpm.vgpm(par, chl, sst, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "kameda05":
        o = kameda05.kameda05(par, chl, sst, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "kosc_vgpm":
        o = kosc_vgpm.kosc_vgpm(par, chl, sst, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "dierssen00":
        o = dierssen00.dierssen00(par, chl, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "eppley85":
        # no depth in the model: drawn to the Morel & Berthon (1989) Zeu for display
        return col(eppley85.eppley85(chl), zeu_morel_berthon1989(chl))
    if key in ("howard_yoder", "carr02"):
        o = howard_yoder.howard_yoder(par, chl, sst, mld,
                                      depth="mld" if key == "howard_yoder" else "zeu",
                                      full_output=True)
        return col(o["NPP"], o["h"])
    if key == "balch92":
        o = balch92.balch92(chl, sst, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "hill13":
        o = hill13.hill13(chl, kd, mld, full_output=True)
        return col(o["NPP"], o["z"])
    if key == "asaoka20":
        o = asaoka20.asaoka20(par, chl / asaoka20.CHL_FACTOR, x["kpar"],
                              full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "cbpm05":
        o = cbpm05.cbpm05(chl, iop["bbp_443"], par, kd, mld, lat, yd, full_output=True)
        return col(o["NPP"], o["zeu"])
    if key == "cbpm2":
        dl = daylength_hours(lat, yd)
        o = cbpm.cbpm2(chl, iop["bbp_443"], par, kd, mld, 0.0, dl, full_output=True)
        return prof(np.r_[0.0, o["z"]], np.r_[o["ppz"][0], o["ppz"]], o["npp"])
    if key == "arteaga16":
        o = arteaga16.arteaga16(par, chl, sst, x["no3"], mld, kd, lat, yd,
                                full_output=True)
        if not o["NPP"] > 0:
            return np.array([0.0]), np.array([0.0]), "column", 0.0
        return col(o["NPP"], o["zeu"])
    raise KeyError(key)


def _goci_profile(x):
    """Daily production profile of the GOCI AbPM from its hourly slots.

    Parameters
    ----------
    x : dict
        Inputs from `_inputs`.

    Returns
    -------
    tuple
        As `production`.
    """
    lat, yd = x["lat"], x["yd"]
    rise, sets = sun_times(lat, yd)
    hours = goci_abpm.GOCI_HOURS
    hours = hours[(hours > rise) & (hours < sets)]
    pt = diurnal.diurnal_par(x["PAR"], lat, yd, hours)
    zen = solar_zenith_deg(lat, yd, hours)
    iop = {n: x[n] for n in ("aph_443", "adg_443", "bbp_443", "bbp_s")}
    z = np.arange(0.0, 200.5, 1.0)
    outs = [goci_abpm.hourly_ipp(p, **iop, zenith_deg=zz, sst=x["sst"],
                                 full_output=True)
            for p, zz in zip(pt, zen)]
    prof = [np.interp(z, o["z"], o["npp_z"], right=0.0) for o in outs]
    tt = np.r_[rise, hours, sets]
    pp_z = np.trapezoid(np.vstack([np.zeros(z.size), *prof, np.zeros(z.size)]), tt,
                        axis=0)
    zeu = max(o["zeu"] for o in outs)
    m = z <= zeu
    npp = goci_abpm.goci_abpm(pt, **iop, lat=lat, yd=yd, hours=hours, sst=x["sst"])
    return z[m], pp_z[m], "profile", float(npp)


def absorption_profile(key, k):
    """Phytoplankton absorption at 443 nm against depth, as the model uses it.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).
    k : int
        Index into `SCENARIOS`.

    Returns
    -------
    z, aph : ndarray or None
        Depths [m] and absorption at 443 nm (or the broadband value) [m-1]; None for
        a model without an absorption term.
    """
    kind = MODELS[key][2]
    x = _inputs(SCENARIOS[k])
    z = np.arange(0.0, 250.5, 0.5)
    if kind == "spectral":
        f = light_field(key, k)
        return f["z"], np.array([np.interp(443.0, f["wl"], a) for a in f["aph"]])
    if kind == "km":
        return z, np.full(z.size, 0.017 * x["chl"])
    if kind == "marra":
        return z, marra03.astar_ps(x["sst"]) * marra03.chl_profile(x["chl"], z)
    if kind == "aph443":
        return z, np.full(z.size, x["aph_443"])
    if kind == "surface443":
        return np.array([0.0]), np.array([x["aph_443"]])
    return None, None


def diurnal_course(key, k, n=200):
    """Surface PAR through the day as the model distributes it.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).
    k : int
        Index into `SCENARIOS`.
    n : int, optional
        Number of points between sunrise and sunset. Default 200.

    Returns
    -------
    hours : ndarray
        Solar time [h].
    frac : ndarray
        Share of the daily PAR per hour [h-1]; for a daily model, the daylight mean
        (the model itself has no diel cycle).
    """
    name, lat, yd, par, *_ = SCENARIOS[k]
    rise, sets = sun_times(lat, yd)
    h = np.linspace(rise, sets, n)
    day = MODELS[key][3]
    if day == "psm":
        date = dt.datetime(2020, 1, 1) + dt.timedelta(days=int(yd) - 1)
        e = np.array([_psm_surface(date, lat, t) for t in h])
    elif day in ("zenith", "goci"):
        e = np.clip(solar_cosine(lat, yd, (h - rise) / (sets - rise)), 0, None)
    elif day == "sine":
        e = np.sin(np.pi * (h - rise) / (sets - rise))
    else:
        e = np.ones_like(h)
    e = e / np.trapezoid(e, h)
    if day == "goci":
        keep = (h >= goci_abpm.GOCI_HOURS[0]) & (h <= goci_abpm.GOCI_HOURS[-1])
        e = np.where(keep, e, np.nan)
    return h, e


def _psm_surface(date, lat, hour):
    """Broadband irradiance of the PSM clear-sky model at one time (relative).

    Parameters
    ----------
    date : datetime
        Day (midnight).
    lat : float
        Latitude [degrees north].
    hour : float
        Solar time [h].

    Returns
    -------
    float
        Direct plus diffuse irradiance integrated over 400-700 nm (arbitrary units).
    """
    from ..config import wavelengths

    ir = surface.instant(date + dt.timedelta(hours=float(hour)), lat, 1.0,
                         wavelengths=wavelengths)
    return float(np.trapezoid(ir["direct"] + ir["diffuse"], wavelengths))


def _others(key, getter):
    """Results of every other model, for the grey background.

    Parameters
    ----------
    key : str
        Model key to leave out.
    getter : callable
        Function of (key, k) that returns what to plot.

    Returns
    -------
    list of list
        One list per scenario of the other models' results.
    """
    return [[getter(m, k) for m in MODELS if m != key] for k in range(len(SCENARIOS))]


def _note(ax, text):
    """Write a note in the middle of an empty panel.

    Parameters
    ----------
    ax : Axes
        Panel.
    text : str
        Note.
    """
    if isinstance(ax, _Null):
        return
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=9, color="0.4", wrap=True)


def _grid(spectral):
    """Figure with a spectral row and a profile row, or only the profile row.

    Parameters
    ----------
    spectral : bool
        Whether the model has a spectral field to show.

    Returns
    -------
    fig : Figure
        The figure.
    ax : ndarray of Axes, shape (2, 3)
        Panels; without a spectral field the top row is hidden and not drawn.
    """
    if spectral:
        return plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained",
                            gridspec_kw=dict(height_ratios=[1.1, 1]))
    fig, bottom = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    ax = np.empty((2, 3), dtype=object)
    ax[0, :] = [_Null() for _ in range(3)]
    ax[1, :] = bottom
    return fig, ax


class _Null:
    """Stand-in for an Axes that ignores every call (the hidden spectral row)."""

    def __getattr__(self, name):
        """Return a function that does nothing.

        Parameters
        ----------
        name : str
            Attribute name.

        Returns
        -------
        callable
            Function that accepts anything and returns None.
        """
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def plot_absorption(key):
    """Phytoplankton absorption a_ph(z, lambda) and a_ph(443) against depth.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).

    Returns
    -------
    Figure
        Top row: a_ph(z, lambda) per scenario on a common log colour scale. Bottom
        row: a_ph(443) against depth, the other models in grey.
    """
    spectral = MODELS[key][2] == "spectral"
    fig, ax = _grid(spectral)
    others = _others(key, absorption_profile)
    mesh = None
    for k, sc in enumerate(SCENARIOS):
        a = ax[0, k]
        if spectral:
            f = light_field(key, k)
            mesh = a.pcolormesh(f["wl"], f["z"], np.clip(f["aph"], 1e-5, None),
                                norm=APH_NORM, cmap="viridis", shading="auto")
            a.set(ylim=(ZMAX, 0))
        else:
            _note(a, "No spectral absorption")
            a.set(ylim=(ZMAX, 0), xlim=(400, 700))
        a.set(title=sc[0], xlabel="Wavelength (nm)")
        a.grid(False)
        b = ax[1, k]
        for z, p in others[k]:
            if z is not None and len(z) > 1:
                b.plot(p, z, color="0.85", lw=1)
        z, p = absorption_profile(key, k)
        if z is None:
            _note(b, "The model has no\nphytoplankton absorption")
        elif len(z) == 1:
            b.plot(p, z, "o", color=SCENARIO_COLORS[k], ms=8)
        else:
            b.plot(p, z, color=SCENARIO_COLORS[k], lw=2.2)
        b.set(xscale="log", xlim=(1e-3, 0.3), ylim=(ZMAX, 0),
              xlabel="$a_{ph}(443)$ (m$^{-1}$)", title="" if spectral else sc[0])
    ax[0, 0].set_ylabel("Depth (m)")
    ax[1, 0].set_ylabel("Depth (m)")
    if mesh is not None:
        fig.colorbar(mesh, ax=list(ax[0, :]), label="$a_{ph}$ (m$^{-1}$)", shrink=0.9)
    return fig


def plot_surface_light(key):
    """Spectrum just below the surface and the course of surface PAR over the day.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).

    Returns
    -------
    Figure
        Left: E(0-, lambda) / PAR(0-) at noon with the ASTM G173 shape in grey.
        Right: share of the daily PAR per hour against solar time.
    """
    from ..config import wavelengths

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    astm = spectra.par_spectrum(wavelengths)
    ax[0].plot(wavelengths, astm / np.trapezoid(astm, wavelengths), color="0.75", lw=3,
               label="ASTM G173")
    has_spectrum = False
    for k, sc in enumerate(SCENARIOS):
        f = light_field(key, k)
        if f is not None and f["Ed"] is not None:
            ax[0].plot(f["wl"], f["Ed"][0], color=SCENARIO_COLORS[k], label=sc[0])
            has_spectrum = True
        h, e = diurnal_course(key, k)
        ax[1].plot(h, e, color=SCENARIO_COLORS[k], label=sc[0])
    if not has_spectrum:
        _note(ax[0], "Broadband model: no surface spectrum")
    ax[0].set(xlabel="Wavelength (nm)",
              ylabel="$E(0^-,\\lambda)$ / PAR$(0^-)$ (nm$^{-1}$)",
              title="Surface spectrum at noon", ylim=(0, None))
    ax[0].legend(fontsize=8)
    day = MODELS[key][3]
    title = {"psm": "Clear-sky model at the true sun angle",
             "zenith": "cos(zenith) between sunrise and sunset",
             "sine": "Half-sine between sunrise and sunset",
             "goci": "cos(zenith), GOCI hourly slots only",
             "daily": "Daily total only (daylight mean shown)"}[day]
    ax[1].set(xlabel="Solar time (h)", ylabel="Share of daily PAR (h$^{-1}$)",
              title=title, xlim=(0, 24), ylim=(0, 0.22))
    ax[1].legend(fontsize=8)
    return fig


def plot_light(key):
    """Spectral irradiance and PAR against depth.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).

    Returns
    -------
    Figure
        Top row: E(z, lambda) / PAR(0-) per scenario on a common log colour scale,
        with the model's euphotic depth (white). Bottom row: PAR(z) / PAR(0-), the
        other models in grey.
    """
    spectral = any(light_field(key,
                               k) is not None and light_field(key, k)["Ed"] is not None
                   for k in range(len(SCENARIOS)))
    fig, ax = _grid(spectral)
    others = _others(key, light_field)
    mesh = None
    for k, sc in enumerate(SCENARIOS):
        f = light_field(key, k)
        a = ax[0, k]
        if f is not None and f["Ed"] is not None:
            mesh = a.pcolormesh(f["wl"], f["z"], np.clip(f["Ed"], 1e-9, None),
                                norm=ED_NORM, cmap="magma", shading="auto")
            a.axhline(f["zeu"], color="w", ls=":", lw=1.2)
        else:
            _note(a, "No spectral light field")
        a.set(title=sc[0], xlabel="Wavelength (nm)", ylim=(ZMAX, 0), xlim=(400, 700))
        a.grid(False)
        b = ax[1, k]
        for g in others[k]:
            if g is not None:
                b.plot(g["par"], g["z"], color="0.85", lw=1)
        if f is not None:
            b.plot(f["par"], f["z"], color=SCENARIO_COLORS[k], lw=2.2)
            b.axhline(f["zeu"], color=SCENARIO_COLORS[k], ls=":", lw=1)
        else:
            _note(b, "The model has no\nlight at depth")
        b.set(xscale="log", xlim=(1e-4, 1.5), ylim=(ZMAX, 0),
              xlabel="PAR$(z)$ / PAR$(0^-)$", title="" if spectral else sc[0])
    ax[0, 0].set_ylabel("Depth (m)")
    ax[1, 0].set_ylabel("Depth (m)")
    if mesh is not None:
        fig.colorbar(mesh, ax=list(ax[0, :]),
                     label="$E(z,\\lambda)$ / PAR$(0^-)$ (nm$^{-1}$)", shrink=0.9)
    return fig


def plot_production(key):
    """Daily production against depth in the three scenarios.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).

    Returns
    -------
    Figure
        One panel per scenario; column models are drawn as a uniform layer to their
        euphotic depth, and the other models are shown in grey.
    """
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    others = _others(key, production)
    for k, sc in enumerate(SCENARIOS):
        a = ax[k]
        for z, p, kind, _ in others[k]:
            if kind != "surface" and len(z) > 1:
                a.plot(p, z, color="0.85", lw=1, ls="--" if kind == "column" else "-")
        z, p, kind, npp = production(key, k)
        c = SCENARIO_COLORS[k]
        if kind == "surface":
            a.plot(p, z, "o", color=c, ms=8, label=f"surface rate {p[0]:.0f}")
        else:
            a.plot(p, z, color=c, lw=2.4, ls="--" if kind == "column" else "-",
                   label=f"{npp:.0f} mg C m$^{{-2}}$ d$^{{-1}}$")
        a.set(title=sc[0], xlabel="PP (mg C m$^{-3}$ d$^{-1}$)", ylim=(ZMAX, 0),
              xlim=(0, None))
        a.legend(fontsize=8, loc="lower right")
    ax[0].set_ylabel("Depth (m)")
    return fig


FAMILY_COLORS = ["#555555", "#6a3d9a", "#a0522d", "#c2185b", "#7a6f00", "#2b6f77"]


def plot_npp_summary(keys, families=None):
    """Column NPP of many models in the three scenarios, as a dot plot.

    Parameters
    ----------
    keys : list of str
        Model keys (see `MODELS`). Models that only give a surface rate are left out.
    families : dict, optional
        Family name for each key. The model names are then coloured by family, with
        a legend.

    Returns
    -------
    Figure
        One row per model, sorted by the gyre-summer value from lowest (top) to
        highest, with the column NPP on a log axis. Values below the axis are drawn
        at its edge as open triangles.
    """
    floor = 10.0
    rows = []
    for key in keys:
        res = [production(key, k) for k in range(len(SCENARIOS))]
        if any(r[2] == "surface" for r in res):
            continue
        rows.append((MODELS[key][0], [r[3] for r in res], key))
    rows.sort(key=lambda r: r[1][0])
    fig, ax = plt.subplots(figsize=(10, 0.26 * len(rows) + 1.4), layout="constrained")
    y = np.arange(len(rows))
    for k, sc in enumerate(SCENARIOS):
        v = np.array([r[1][k] for r in rows])
        low = v < floor
        ax.scatter(v[~low], y[~low], color=SCENARIO_COLORS[k], s=30, zorder=3,
                   label=sc[0], edgecolor="w", linewidth=0.8)
        ax.scatter(np.full(low.sum(), floor), y[low], marker="<", s=30, zorder=3,
                   facecolor="none", edgecolor=SCENARIO_COLORS[k])
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    leg = ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                    title="Scenario", title_fontsize=8)
    if families:
        present = {families[r[2]] for r in rows}
        names = [n for n in dict.fromkeys(families.values()) if n in present]
        cols = {n: FAMILY_COLORS[i % len(FAMILY_COLORS)] for i, n in enumerate(names)}
        for lab, r in zip(ax.get_yticklabels(), rows):
            lab.set_color(cols[families[r[2]]])
        handles = [plt.Line2D([], [], ls="", marker="s", ms=7, color=cols[n])
                   for n in names]
        ax.add_artist(leg)
        ax.legend(handles, names, fontsize=8, loc="upper left",
                  bbox_to_anchor=(1.01, 0.8), title="Family", title_fontsize=8,
                  labelcolor=[cols[n] for n in names])
    top = max(max(r[1]) for r in rows) * 1.4
    ax.set(xscale="log", xlim=(floor * 0.9, top), ylim=(len(rows) - 0.3, -0.7),
           xlabel="Column NPP (mg C m$^{-2}$ d$^{-1}$)")
    return fig


def plot_absorption_uniform(groups):
    """Absorption of the models whose a_ph does not change with depth.

    Parameters
    ----------
    groups : list of (str, str)
        Label and model key for each model or group of identical models.

    Returns
    -------
    Figure
        Top row: the surface a_ph(lambda) of the spectral models per scenario.
        Bottom row: a_ph(443) per model (a dot for each scenario panel).
    """
    n = len(groups)
    fig, ax = plt.subplots(2, 3, figsize=(12, 3.4 + 0.24 * n), layout="constrained",
                           gridspec_kw=dict(height_ratios=[1.0, 0.25 + 0.06 * n]))
    cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
    y = np.arange(len(groups))
    for k, sc in enumerate(SCENARIOS):
        a, b = ax[0, k], ax[1, k]
        for i, (label, key) in enumerate(groups):
            col = cmap(i % cmap.N)
            if MODELS[key][2] == "spectral":
                f = light_field(key, k)
                a.plot(f["wl"], f["aph"][0], color=col, lw=1.6, label=label)
            z, p = absorption_profile(key, k)
            b.scatter(p[0], i, color=col, s=30, zorder=3)
        a.set(title=sc[0], xlabel="Wavelength (nm)", yscale="log", xlim=(400, 700))
        b.set(xscale="log", xlim=(1e-3, 0.3), xlabel="$a_{ph}(443)$ (m$^{-1}$)",
              ylim=(len(groups) - 0.5, -0.5))
        b.set_yticks(y, [g[0] for g in groups] if k == 0 else [], fontsize=8)
    ax[0, 0].set_ylabel("$a_{ph}(0, \\lambda)$ (m$^{-1}$)")
    ax[0, 2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return fig


def euphotic_depths(key):
    """Euphotic depth of a model and the 1 % depth of its light field.

    Parameters
    ----------
    key : str
        Model key (see `MODELS`).

    Returns
    -------
    zeu, z1 : ndarray or None
        For the three scenarios: the euphotic depth the model uses [m], and the depth
        where its PAR falls to 1 % of the surface value [m] (NaN if deeper than the
        light field). None for a model without light at depth.
    """
    zeu, z1 = [], []
    for k in range(len(SCENARIOS)):
        f = light_field(key, k)
        if f is None:
            return None, None
        zeu.append(f["zeu"])
        par = np.asarray(f["par"], float)
        below = np.nonzero(par <= 0.01)[0]
        if below.size == 0 or below[0] == 0:
            z1.append(np.nan)
        else:
            i = below[0]
            z1.append(float(np.interp(np.log(0.01), np.log(par[[i, i - 1]]),
                                      np.asarray(f["z"])[[i, i - 1]])))
    return np.array(zeu, float), np.array(z1, float)


def plot_zeu_summary(groups):
    """Euphotic depths of many models in the three scenarios, as a dot plot.

    Parameters
    ----------
    groups : list of (str, str)
        Label and model key for each model or group of models with identical depths.

    Returns
    -------
    Figure
        One row per group, sorted by the gyre-summer euphotic depth from shallowest
        (top) to deepest. Filled dots: the euphotic depth the model uses. Open
        circles: the 1 % PAR depth of its light field, where it differs by more
        than 1 m.
    """
    rows = [(label, *euphotic_depths(key)) for label, key in groups]
    rows = [r for r in rows if r[1] is not None]
    rows.sort(key=lambda r: r[1][0])
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(rows) + 1.4), layout="constrained")
    y = np.arange(len(rows))
    for k, sc in enumerate(SCENARIOS):
        zeu = np.array([r[1][k] for r in rows])
        z1 = np.array([r[2][k] for r in rows])
        ax.scatter(zeu, y, color=SCENARIO_COLORS[k], s=30, zorder=3, label=sc[0],
                   edgecolor="w", linewidth=0.8)
        d = np.isfinite(z1) & (np.abs(z1 - zeu) > 1.0)
        ax.scatter(z1[d], y[d], s=30, zorder=3, facecolor="none",
                   edgecolor=SCENARIO_COLORS[k])
    ax.scatter([], [], s=30, facecolor="none", edgecolor="0.4",
               label="1 % PAR depth, where different")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set(xlim=(0, None), ylim=(len(rows) - 0.3, -0.7), xlabel="Euphotic depth (m)")
    ax.legend(fontsize=8, loc="upper right")
    return fig


def zeu_table(groups):
    """Euphotic depths as a table.

    Parameters
    ----------
    groups : list of (str, str)
        Label and model key for each model or group of models.

    Returns
    -------
    pandas.DataFrame
        Euphotic depth and 1 % PAR depth [m] per scenario, one row per group.
    """
    import pandas as pd

    rows = []
    for label, key in groups:
        zeu, z1 = euphotic_depths(key)
        if zeu is None:
            continue
        row = {"model": label}
        for k, sc in enumerate(SCENARIOS):
            row[f"{sc[0]}: Zeu"] = zeu[k]
            row[f"{sc[0]}: 1 % PAR"] = z1[k]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values(
        f"{SCENARIOS[0][0]}: Zeu").round(1)
