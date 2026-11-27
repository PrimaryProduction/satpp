"""Son et al. (2005) Yellow Sea bio-optical primary production model.

Yellow Sea bio-optical primary production model:
Son, Campbell, Dowell, Yoo & Noh (2005), "Primary production in the Yellow Sea
determined by ocean color remote sensing", Mar. Ecol. Prog. Ser. 303, 91-103,
doi:10.3354/meps303091.

The model is the PSM in its Platt & Sathyendranath (1988) form, spectrally integrated,
with Yellow Sea parameters; Kulk et al. (2020, the PSM modules in this package) is a
later iteration of the same model. A SeaWiFS-era (polar-orbiter) model, listed with the
geostationary models because it is the regional base the GOCI algorithms grew from: the
province parameters, the Secchi-based attenuation for turbid water and the Gaussian Chl
profiles of the Yellow Sea.

    IPP    = int_t1^t2 int_0^Zeu B(z) aB E(z,t) / sqrt(1 + (aB E(z,t) / PmB)^2)
             dz dt                                                            (Eq. 2)
    E(z,t) = E(0,t) exp(-kd z)
    B(z)   = B0 + h / (sigma sqrt(2 pi)) exp(-(z - zm)^2 / (2 sigma^2))          (Eq. 3)
    kd     = 1.44 / SD (Kirk 1994),  SD = 6.4023 nLw(555)^-0.7269
    Zeu    = 4.6 / kd = 3.2 SD

Photosynthetic parameters and profiles are province averages for May and September (the
only months with P-E data) in three sub-regions: Chinese Coastal Waters (CCW, < 50 m),
Mid-Yellow Sea (MYS, > 50 m) and Korean Coastal Waters (KCW, < 50 m). The paper found no
relation between PmB and SST in its 141 P-E curves, so it chose the province approach
over a VGPM-style P^B_opt(SST).

Sources of the numbers below:
  * Gaussian parameters: printed in Fig. 7 (B0 mg m-3, zm m, h mg m-2, sigma m).
  * aB and PmB: the paper refers to a Table 2 that is not in the published PDF. The
    values were read from the vector paths of Fig. 6 (means; the error bars are 95 %
    CIs), to about +-0.0005 for aB and +-0.05 for PmB. Fig. 6's caption says
    "December"; the text and axis labels say September.
  * Eq. 2's P-E form is garbled in the PDF text layer; the pieces match the Smith (1936)
    function written above. `pe="exp"` uses Platt et al. (1980) without inhibition
    instead.
  * The paper does not say how the satellite Chl sets the Gaussian. Default
    `profile="scaled"` scales the province profile so B(0) equals the satellite Chl
    (Platt et al. 1988 convention). "absolute" uses the printed profile as is, "uniform"
    a constant B = Chl (the paper's treatment of well-mixed water, which it identified
    from nLw(670) and modelled temperature; that classifier is unpublished).
  * Chl itself: Ahn (2004) Yellow Sea band ratio, Chl = 1.05 (Rrs490/Rrs555)^-1.70, read
    from a garbled equation (sign and digits uncertain); provided as `chl_ahn04` for
    completeness.
  * E(0,t): SeaWiFS daily PAR spread over the day with a sine; pass hourly values (e.g.
    from GOCI) through `par_t`/`hours`.
Units: PAR mol photons m-2 d-1; aB mg C (mg Chl)-1 h-1 (umol photons m-2 s-1)-1;
PmB mg C (mg Chl)-1 h-1. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..chlorophyll.profiles import shifted_gaussian
from ..light.diurnal import sine_day
from ..optics.attenuation import kd_from_secchi
from ..physiology import pi_curves

# (aB, PmB) read from Fig. 6
PE = {("CCW", 5): (0.0176, 3.89), ("MYS", 5): (0.0222, 4.00),
      ("KCW", 5): (0.0204, 6.50),
      ("CCW", 9): (0.0248, 5.83), ("MYS", 9): (0.0303, 5.39),
      ("KCW", 9): (0.0234, 6.67)}
# (B0, zm, h, sigma) printed in Fig. 7
GAUSS = {("CCW", 5): (1.43, 13.01, 19.05, 6.06), ("MYS", 5): (0.79, 30.66, 23.45, 7.55),
         ("KCW", 5): (1.76, 17.10, 21.22, 5.32), ("CCW", 9): (0.96, 14.69, 5.54, 6.91),
         ("MYS", 9): (0.44, 23.75, 12.35, 7.36), ("KCW", 9): (0.66, 7.80, 4.44, 5.45)}


def chl_ahn04(rrs490, rrs555):
    """Yellow Sea band-ratio Chl of Ahn (2004).

    Parameters
    ----------
    rrs490, rrs555 : float or array_like
        Remote-sensing reflectance at 490 and 555 nm [sr-1].

    Returns
    -------
    float or ndarray
        Chl [mg m-3], ``1.05 (Rrs490 / Rrs555)^-1.70``.
    """
    return 1.05 * (np.asarray(rrs490, float) / np.asarray(rrs555, float)) ** -1.70


def secchi_from_nlw555(nlw555):
    """Secchi depth from SeaWiFS nLw(555) (r2 = 0.78, 300 match-ups).

    Parameters
    ----------
    nlw555 : float or array_like
        Normalised water-leaving radiance at 555 nm [mW cm-2 um-1 sr-1].

    Returns
    -------
    float or ndarray
        Secchi depth [m].
    """
    return 6.4023 * np.asarray(nlw555, float) ** -0.7269


def son05(PAR, chl, region, month, lat, yd, sd=None, nlw555=None, kd=None,
          profile="scaled",
          pe="smith", par_t=None, hours=None, alpha=None, pmb=None, dz=0.5, nt=48,
          full_output=False):
    """Daily production of the Yellow Sea model of Son et al. (2005).

    The PSM in its Platt & Sathyendranath (1988) form with province parameters and
    Secchi-based attenuation. Attenuation comes from `kd`, `sd` or `nlw555`, in that
    order. Hourly PAR `par_t` at `hours` replaces the sine-shaped day when given.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    region : {'CCW', 'MYS', 'KCW'}
        Province: Chinese coastal, mid-Yellow Sea or Korean coastal water.
    month : {5, 9}
        Month of the province parameters.
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sd : float, optional
        Secchi depth [m].
    nlw555 : float, optional
        nLw(555) [mW cm-2 um-1 sr-1].
    kd : float, optional
        K_PAR [m-1].
    profile : {'scaled', 'absolute', 'uniform'}, optional
        Province Gaussian scaled to the surface Chl (default), as printed, or uniform.
    pe : {'smith', 'exp'}, optional
        P-I curve. Default 'smith'.
    par_t : array_like, optional
        PAR [mol photons m-2 h-1] at `hours`.
    hours : array_like, optional
        Local solar times of `par_t` [h].
    alpha, pmb : float, optional
        Override the province alpha^B and P^B_m.
    dz : float, optional
        Depth step [m]. Default 0.5.
    nt : int, optional
        Time steps over the day. Default 48.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily production [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``z``, ``pp_z``, ``B``, ``kd``, ``zeu``, ``sd``, ``alpha``, ``pmb`` and ``DL``.
    """
    key = (region, int(month))
    aB, Pm = PE[key]
    aB = aB if alpha is None else alpha
    Pm = Pm if pmb is None else pmb
    if kd is None:
        if sd is None:
            if nlw555 is None:
                raise ValueError("give kd, sd or nlw555")
            sd = secchi_from_nlw555(nlw555)
        kd = kd_from_secchi(sd)
    kd = float(kd)
    zeu = 4.6 / kd
    z = np.arange(0, zeu + dz / 2, dz)
    g = GAUSS[key]
    if profile == "scaled":
        B = chl * shifted_gaussian(z, *g) / shifted_gaussian(0.0, *g)
    elif profile == "absolute":
        B = shifted_gaussian(z, *g)
    elif profile == "uniform":
        B = np.full_like(z, chl)
    else:
        raise ValueError(profile)

    DL = daylength_hours(lat, yd)
    if par_t is None:                                   # sine over the photoperiod
        t = (np.arange(nt) + 0.5) / nt * DL             # hours since sunrise
        E0 = sine_day(PAR, DL, t)                                     # mol m-2 h-1
        dt = DL / nt
    else:
        rise = 12 - DL / 2
        tt = np.concatenate([[rise], np.asarray(hours, float), [rise + DL]])
        ee = np.concatenate([[0.0], np.asarray(par_t, float), [0.0]])
        t = np.linspace(rise, rise + DL, nt)
        E0 = np.interp(t, tt, ee)
        dt = t[1] - t[0]
    E0_umol = E0 * 1e6 / 3600.0                          # umol photons m-2 s-1
    Ez = np.outer(E0_umol, np.exp(-kd * z))              # (t, z)
    if pe == "smith":
        PB = pi_curves.smith(Ez, aB, Pm)
    elif pe == "exp":
        PB = pi_curves.exponential(Ez, aB, Pm)
    else:
        raise ValueError(pe)
    pp_z = (PB * B).sum(axis=0) * dt                     # mg C m-3 d-1
    if par_t is not None:
        pp_z = np.trapezoid(PB * B, t, axis=0)
    ipp = np.trapezoid(pp_z, z)
    if not full_output:
        return float(ipp)
    return dict(NPP=float(ipp), z=z, pp_z=pp_z, B=B, kd=kd, zeu=zeu,
                sd=None if sd is None else float(sd), alpha=aB, pmb=Pm, DL=DL)
