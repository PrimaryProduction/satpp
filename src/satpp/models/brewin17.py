"""Size-fractionated production model of Brewin et al. (2017) and Curran et al. (2018).

Brewin et al. (2017) built a three-size-class version of the Platt et al. (1980)
production model for the Atlantic Ocean from Atlantic Meridional Transect (AMT) data:

    P = ∫_0^D ∫_0^1.5Zp Σ_i B_i P^B_m,i [1 - exp(-α^B_i I(z,t) / P^B_m,i)] dz dt

with i = small (< 2 µm), medium (2-10 µm) and large cells (> 10 µm). Every part is
driven by surface Chl (B_s), daily PAR and, in the Atlantic version, the mixed-layer
depth (Z_m):

* Euphotic depth, Eq. (3):  Zp = 10^(qa + qb x + qc x^2 + qd x^3),  x = log10 B_s
  (Morel et al. 2007 form, refitted).
* Chl profile, Eqs. (4)-(5): a shifted Gaussian normalised to B_s,
  B(ζ)/B_s = 1 - S ζ + B_m exp{-[(ζ - ζ_m)/σ]^2},  ζ = z/Zp,
  with B_m = 10^(E log10 B_s + F) and ζ_m = G log10 B_s + H. Mixed waters
  (Zp/Z_m < 1) are uniform, and the profile moves linearly between the two forms for
  1 ≤ Zp/Z_m ≤ 1.5.
* Size classes, Eqs. (6)-(9): B_1,2 = B^m_1,2 [1 - exp(-S_1,2 B)], B_1 = B^m_1
  [1 - exp(-S_1 B)], B_2 = B_1,2 - B_1, B_3 = B - B_1,2 (Brewin et al. 2010).
* Photosynthesis, Eqs. (13)-(14): P^B_m,i = P^Bs_m,i exp(-S^P_i ζ),
  α^B_i = α^Bs_i exp(-S^α_i ζ).
* Light, Eqs. (15)-(19): I_m(0+) = π PAR / (2D), 2 % reflected at the surface,
  I(0-, t) = I_m(0-) sin(π t / D) / 3600 in µmol m-2 s-1 at hourly steps, and
  I(z, t) = I(0-, t) exp[-K(z) z] (but see below), with
  K(z) = (K_Zp - K_c) B(z) / <B> + K_c,  K_Zp = 4.6 / Zp,  K_c = 4.6 / Zp(0.01).
  <B> is the mean Chl of the profile down to 1.5 Zp.

* Day length from latitude and day of year with the CBM model of Forsythe et al.
  (1995), Eqs. (1)-(3), with sunrise and sunset at the upper limb of the sun and
  refraction (0.8333°).

Bob Brewin provided Python notebooks of both models. With the default
``numerics='original'`` this module reproduces them to round-off, and with them
the worked example of Brewin et al. (2017, Fig. 9: 20° N, day 150, B_s = 0.08,
PAR = 50, Z_m = 50 m), 140, 65 and 27 mg C m-2 d-1 for the three classes. The
code settles three points the papers leave open:

* Light is attenuated layer by layer, I(z_i) = I(z_i-1) exp[-K(z_i) Δz], so the
  light at depth depends on the Chl above it. Eq. (17) as printed, exp[-K(z) z],
  uses only the Chl at z and gives 109, 51 and 18 in the worked example.
  ``light='printed'`` gives the literal Eq. (17).
* <B> is the mean of the profile to 1.5 Zp (Curran et al. 2018 describe it as the
  mean within the euphotic zone).
* The day length counts from the upper limb of the sun with refraction.

The code integrates on coarse grids: 21 depths to 1.5 Zp and 13 times from sunrise
to sunset (Brewin) or whole hours from sunrise, which stops up to an hour before
sunset (Curran). ``numerics='fine'`` integrates on a fine depth grid with the
trapezoidal optical depth and hourly steps to sunset. That raises production by
about 5 % in the worked example (244 against 233) and 7 % in the Curran example.

Curran et al. (2018) retuned the photosynthesis parameters for the UK shelf seas
(Western English Channel and Celtic Sea, Table 1) and the Chl profile (Section 3.4):
S = 0.432, B_m = 10^(-0.8 log10 B_s - 0.04), ζ_m = 0.492 and σ = 0.166, always
stratified, with no mixed-layer depth. They used the size classes < 2, 2-20 and
> 20 µm with the North Atlantic size-class parameters of Brewin et al. (2017b, Front.
Mar. Sci.): C^m_p,n = 0.82, C^m_p = 0.13, D_p,n = 0.87, D_p = 0.73, with S = D / C^m.
They kept the euphotic depth of Brewin et al. (2017).

Brewin, R. J. W., Tilstone, G. H., Jackson, T., Cain, T., Miller, P. I., Lange, P. K.,
Misra, A. & Airs, R. L. (2017). Modelling size-fractionated primary production in the
Atlantic Ocean from remote sensing. Prog. Oceanogr. 158, 130-149.
Brewin, R. J. W., Ciavatta, S., Sathyendranath, S. et al. (2017b). Uncertainty in
ocean-color estimates of chlorophyll for phytoplankton groups. Front. Mar. Sci. 4, 104.
Curran, K., Brewin, R. J. W., Tilstone, G. H., Bouman, H. A. & Hickman, A. (2018).
Estimation of size-fractionated primary production from satellite ocean colour in UK
shelf seas. Remote Sens. 10, 1389.
Forsythe, W. C., Rykiel, E. J., Stahl, R. S., Wu, H. & Schoolfield, R. M. (1995). A
model comparison for daylength as a function of latitude and day of year. Ecol.
Model. 80, 87-95.

Units: PAR mol photons m-2 d-1, Chl mg m-3, depths m. Returns mg C m-2 d-1.
"""
import numpy as np

# Brewin et al. (2017), Table 2
ZEU = dict(qa=1.525, qb=-0.488, qc=-0.020, qd=0.013)
# Chl profile parameters: Brewin et al. (2017), Table 2, and Curran et al. (2018),
# Section 3.4 (zm is a constant there, so G = 0).
PROFILES = {
    "brewin17": dict(S=0.325, E=-0.785, F=-0.285, G=-0.219, H=0.719, sigma=0.295),
    "curran18": dict(S=0.432, E=-0.8, F=-0.04, G=0.0, H=0.492, sigma=0.166),
}
PROFILE = PROFILES["brewin17"]
PARAMS = {
    "brewin17": dict(
        size=dict(Bm12=1.28, Bm1=0.60, S12=0.75, S1=1.21),
        pm=(3.46, 5.13, 6.05), sp=(0.68, 0.59, 0.35),
        alpha=(0.011, 0.014, 0.016), sa=(-0.32, -0.12, -0.07),
        classes=("< 2 µm", "2-10 µm", "> 10 µm"), mixed=True),
    # Curran et al. (2018), Table 1 (UK shelf), with the slopes of S_alpha to three
    # decimals as in the authors' code; size classes from Brewin et al. 2017b.
    "curran18": dict(
        size=dict(Bm12=0.82, Bm1=0.13, S12=0.87 / 0.82, S1=0.73 / 0.13),
        pm=(5.51, 4.43, 4.27), sp=(0.45, 0.38, 0.49),
        alpha=(0.062, 0.050, 0.050), sa=(0.301, 0.254, 0.507),
        classes=("< 2 µm", "2-20 µm", "> 20 µm"), mixed=False),
}
SURFACE_REFLECTANCE = 0.02
CHL_KC = 0.01
SUN_ALTITUDE = 0.8333   # degrees: sunrise and sunset at the upper limb, refracted


def daylength(lat, yd, p=SUN_ALTITUDE):
    """Day length from the CBM model of Forsythe et al. (1995).

    Parameters
    ----------
    lat : float or array_like
        Latitude [degrees].
    yd : float or array_like
        Day of year.
    p : float, optional
        Angle of the sun's centre below the horizon at sunrise and sunset
        [degrees]. Default 0.8333, the upper limb with refraction, as in the
        authors' code; 0 gives sunrise and sunset at the sun's centre.

    Returns
    -------
    ndarray
        Day length [h].
    """
    yd = np.asarray(yd, float)
    theta = 0.2163108 + 2 * np.arctan(0.9671396 * np.tan(0.00860 * (yd - 186)))
    phi = np.arcsin(0.39795 * np.cos(theta))
    lr = np.deg2rad(lat)
    arg = ((np.sin(np.deg2rad(p)) + np.sin(lr) * np.sin(phi))
           / (np.cos(lr) * np.cos(phi)))
    return 24.0 - 24.0 / np.pi * np.arccos(np.clip(arg, -1, 1))


def zeu(chl):
    """Euphotic (1 % PAR) depth from surface Chl, Eq. (3).

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        Zp [m].
    """
    x = np.log10(np.asarray(chl, float))
    q = ZEU
    return 10.0 ** (q["qa"] + q["qb"] * x + q["qc"] * x**2 + q["qd"] * x**3)


def chl_profile(chl, z, zp=None, mld=None, version="brewin17"):
    """Total Chl profile, Eqs. (4)-(5).

    Parameters
    ----------
    chl : float
        Surface Chl B_s [mg m-3].
    z : array_like
        Depths [m].
    zp : float, optional
        Euphotic depth [m]; from `chl` by default.
    mld : float, optional
        Mixed-layer depth [m]. ``None`` always uses the stratified profile, as in
        Curran et al. (2018).
    version : {'brewin17', 'curran18'}, optional
        Profile parameters of Brewin et al. (2017, Table 2) or Curran et al. (2018,
        Section 3.4).

    Returns
    -------
    ndarray
        B(z) [mg m-3].
    """
    p = PROFILES[version]
    zp = zeu(chl) if zp is None else zp
    zeta = np.asarray(z, float) / zp
    bm = 10.0 ** (p["E"] * np.log10(chl) + p["F"])
    zm = p["G"] * np.log10(chl) + p["H"]
    strat = chl * (1 - p["S"] * zeta + bm * np.exp(-(((zeta - zm) / p["sigma"]) ** 2)))
    if mld is None:
        return strat
    ratio = zp / mld
    if ratio < 1.0:
        return np.full_like(zeta, chl)
    if ratio > 1.5:
        return strat
    xi = (ratio - 1.0) / 0.5
    return xi * strat + (1 - xi) * chl


def size_classes(chl, version="brewin17"):
    """Chl of the three size classes, Eqs. (6)-(9).

    Parameters
    ----------
    chl : float or array_like
        Total Chl [mg m-3].
    version : {'brewin17', 'curran18'}, optional
        Parameter set.

    Returns
    -------
    tuple of ndarray
        Chl of small, medium and large cells [mg m-3].
    """
    s = PARAMS[version]["size"]
    b = np.asarray(chl, float)
    b12 = s["Bm12"] * (1 - np.exp(-s["S12"] * b))
    b1 = s["Bm1"] * (1 - np.exp(-s["S1"] * b))
    return b1, b12 - b1, b - b12


def photophysiology(zeta, version="brewin17"):
    """Size-class P^B_m and α^B against dimensionless depth, Eqs. (13)-(14).

    Parameters
    ----------
    zeta : array_like
        z / Zp.
    version : {'brewin17', 'curran18'}, optional
        Parameter set.

    Returns
    -------
    pm, alpha : ndarray
        Shape (3, len(zeta)). P^B_m [mg C (mg Chl)-1 h-1] and α^B
        [mg C (mg Chl)-1 h-1 (µmol photons m-2 s-1)-1].
    """
    p = PARAMS[version]
    zeta = np.atleast_1d(np.asarray(zeta, float))
    pm = np.array(p["pm"])[:, None] * np.exp(-np.array(p["sp"])[:, None] * zeta)
    alpha = np.array(p["alpha"])[:, None] * np.exp(-np.array(p["sa"])[:, None] * zeta)
    return pm, alpha


def kpar(b, z, zp):
    """Depth-dependent PAR attenuation, Eqs. (18)-(19).

    Parameters
    ----------
    b : array_like
        Chl profile [mg m-3].
    z : array_like
        Depths of `b` [m].
    zp : float
        Euphotic depth [m].

    Returns
    -------
    ndarray
        K(z) [m-1]. <B> is the mean of the profile down to 1.5 Zp, as in the
        authors' code.
    """
    b = np.asarray(b, float)
    kc = 4.6 / zeu(CHL_KC)
    return (4.6 / zp - kc) * b / np.mean(b[np.asarray(z) <= 1.5 * zp + 1e-9]) + kc


def _grids(zp, D, version, numerics, dz):
    """Depth and time grids.

    Parameters
    ----------
    zp : float
        Euphotic depth [m].
    D : float
        Day length [h].
    version : {'brewin17', 'curran18'}
        Parameter set.
    numerics : {'original', 'fine'}
        Grids of the authors' code, or a fine grid.
    dz : float
        Depth step [m] for ``numerics='fine'``.

    Returns
    -------
    z, t : ndarray
        Depths [m] and times after sunrise [h].
    """
    if numerics == "original":
        z = np.linspace(0.0, 1.5 * zp, 21)
        if version == "curran18":
            t = np.arange(int(np.floor(D)) + 1, dtype=float)
        else:
            t = np.arange(13) / 12.0 * D
    else:
        z = np.arange(0.0, 1.5 * zp + dz / 2, dz)
        t = np.append(np.arange(0.0, D, 1.0), D)
    return z, t


def brewin17(PAR, chl, lat, yd, mld=None, version="brewin17", light="integrated",
             numerics="original", dz=0.5, full_output=False):
    """Daily size-fractionated column NPP.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees].
    yd : float
        Day of year.
    mld : float, optional
        Mixed-layer depth [m]. Used only by the Atlantic version; ``None`` gives
        the stratified profile.
    version : {'brewin17', 'curran18'}, optional
        Atlantic (Brewin et al. 2017) or UK shelf (Curran et al. 2018) parameters.
    light : {'integrated', 'printed'}, optional
        Attenuate with the optical depth ∫ K dz (default), or with K(z) z as printed
        in Eq. (17).
    numerics : {'original', 'fine'}, optional
        'original' (default) uses the grids of the authors' code: 21 depths to
        1.5 Zp, layer-by-layer attenuation with K at the bottom of each layer, and
        13 times from sunrise to sunset (Brewin) or whole hours from sunrise
        (Curran). 'fine' uses `dz`, the trapezoidal optical depth and hourly steps
        to sunset.
    dz : float, optional
        Depth step [m] for ``numerics='fine'``.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``NPP_i``
        (the three size classes), ``z``, ``chl_z``, ``chl_i`` (3, nz), ``K``,
        ``pp_z`` (3, nz) [mg C m-3 d-1], ``zeu`` and ``daylength``.
    """
    if version == "curran18":
        mld = None
    if not (chl > 0 and PAR > 0):
        out = dict(NPP=0.0, NPP_i=np.zeros(3))
        return out if full_output else 0.0
    D = float(daylength(lat, yd))
    if D <= 0:
        out = dict(NPP=0.0, NPP_i=np.zeros(3))
        return out if full_output else 0.0
    zp = float(zeu(chl))
    z, t = _grids(zp, D, version, numerics, dz)
    b = chl_profile(chl, z, zp, mld, version)
    bi = np.array(size_classes(b, version))
    k = kpar(b, z, zp)
    if light == "printed":
        tau = k * z
    elif numerics == "original":
        tau = np.concatenate([[0.0], np.cumsum(k[1:] * np.diff(z))])
    else:
        tau = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(z))])
    pm, alpha = photophysiology(z / zp, version)

    im0 = (1 - SURFACE_REFLECTANCE) * np.pi * PAR * 1e6 / (2 * D)     # µmol m-2 h-1
    i0 = im0 * np.sin(np.pi * t / D) / 3600.0                         # µmol m-2 s-1
    iz = i0[:, None] * np.exp(-tau)[None, :]                         # (nt, nz)
    pb = pm[:, None, :] * (1 - np.exp(-alpha[:, None, :] * iz[None] / pm[:, None, :]))
    pp_z = np.trapezoid(bi[:, None, :] * pb, t, axis=1)               # (3, nz) per day
    npp_i = np.trapezoid(pp_z, z, axis=1)
    npp = float(npp_i.sum())
    if full_output:
        return dict(NPP=npp, NPP_i=npp_i, z=z, chl_z=b, chl_i=bi, K=k, pp_z=pp_z,
                    zeu=zp, daylength=D, classes=PARAMS[version]["classes"])
    return npp


def curran18(PAR, chl, lat, yd, light="integrated", numerics="original", dz=0.5,
             full_output=False):
    """Daily NPP with the UK shelf parameters of Curran et al. (2018).

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees].
    yd : float
        Day of year.
    light : {'integrated', 'printed'}, optional
        Attenuation, as for :func:`brewin17`.
    numerics : {'original', 'fine'}, optional
        Grids, as for :func:`brewin17`.
    dz : float, optional
        Depth step [m] for ``numerics='fine'``.
    full_output : bool, optional
        Return a dict of intermediate fields, as for :func:`brewin17`.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1].
    """
    return brewin17(PAR, chl, lat, yd, None, "curran18", light, numerics, dz,
                    full_output)
