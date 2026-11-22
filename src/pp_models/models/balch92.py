"""Satellite P^B_m / K model of Balch et al. (1992).

Balch et al. (1992) compiled about 5000 14C stations and tested the classic
depth-integrated models against them. For satellite use they chose the P^B_m / K form
of Bannister (1974), Smith & Baker (1978) and Eppley et al. (1985) and gave it
satellite parameterisations:

    P   = 2.3 Ck P^B_m / K                               mg C m-2 d-1   (Eq. 4)
    K   = 1 / 10^(-0.39 log10(Csat) + 0.80)              m-1            (Eq. 11)
    p   = 0.706 + 8.87e-2 log10(Csat) - 7.48e-3 log10(Csat^2)           (Eq. 12)
    Ck  = p Csat                                         mg Chl m-3
    P^B_m = 10^(2.21 - 0.054 SST)                        mg C (mg Chl)-1 d-1  (Eq. 13)

Csat is the satellite pigment (Chl a plus phaeopigment, as from CZCS) and p the
fraction of it that is Chl a. The factor 2.3 is the optical depth of the production
maximum. Depth enters only through K, so the model has no depth coordinate.

P^B_m falls with temperature: Balch et al. read it as nutrient limitation in warm
water outweighing the Eppley (1972) temperature effect.

Eq. 12 is printed with 8.87x10^-1, which gives p < 0 below Csat = 0.16 and p > 1
above 2.2 mg m-3, while the paper reports a mean p of 0.76. The module uses 8.87e-2,
which keeps p between 0.6 and 0.8 for 0.03 to 30 mg m-3; pass ``p_slope=0.887`` for
the printed value.

Balch, W., Evans, R., Brown, J., Feldman, G., McClain, C. & Esaias, W. (1992). The
remote sensing of ocean primary productivity: use of a new data compilation to test
satellite algorithms. J. Geophys. Res. 97, 2279-2293.

Units: pigment mg m-3, SST degrees C. Returns mg C m-2 d-1.
"""
import numpy as np


def k_balch(csat):
    """Diffuse attenuation from satellite pigment (Eq. 11).

    Parameters
    ----------
    csat : float or array_like
        Satellite pigment [mg m-3].

    Returns
    -------
    ndarray
        K [m-1].
    """
    return 1.0 / 10.0 ** (-0.39 * np.log10(np.asarray(csat, float)) + 0.80)


def chl_fraction(csat, p_slope=8.87e-2):
    """Fraction of the satellite pigment that is Chl a (Eq. 12).

    Parameters
    ----------
    csat : float or array_like
        Satellite pigment [mg m-3].
    p_slope : float, optional
        Coefficient of log10(Csat). Default 8.87e-2 (see the module docstring; the
        paper prints 8.87e-1).

    Returns
    -------
    ndarray
        p, the Chl a fraction.
    """
    lc = np.log10(np.asarray(csat, float))
    return 0.706 + p_slope * lc - 7.48e-3 * 2.0 * lc


def pbm(sst):
    """Water-column P^B_m from temperature (Eq. 13).

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].

    Returns
    -------
    ndarray
        P^B_m [mg C (mg Chl)-1 d-1].
    """
    return 10.0 ** (2.21 - 0.054 * np.asarray(sst, float))


def balch92(csat, sst, p_slope=8.87e-2, full_output=False):
    """Daily NPP of the Balch et al. (1992) P^B_m / K model.

    ``P = 2.3 p Csat P^B_m(SST) / K(Csat)``.

    Parameters
    ----------
    csat : float
        Satellite pigment [mg m-3]. Modern satellite Chl can be passed here; the
        model then treats it as pigment and takes the fraction p of it as Chl a.
    sst : float
        Sea surface temperature [degrees C].
    p_slope : float, optional
        Coefficient of log10(Csat) in Eq. 12. Default 8.87e-2.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``K``,
        ``p``, ``Ck``, ``pbm`` and ``zeu`` (4.6 / K) [m].
    """
    pb = float(pbm(sst))
    if csat == 0:                      # the limit: P goes to zero as Csat^0.61
        k, p, ck, npp = 0.0, np.nan, 0.0, 0.0
    else:
        k = float(k_balch(csat))
        p = float(chl_fraction(csat, p_slope))
        ck = p * csat
        npp = 2.3 * ck * pb / k
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), K=k, p=p, Ck=ck, pbm=pb, zeu=4.6 / k if k else np.inf)
