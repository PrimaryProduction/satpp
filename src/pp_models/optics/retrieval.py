"""Remote-sensing reflectance and the retrievals that turn it into model inputs.

A simple forward model gives Rrs from IOPs, and the standard retrievals give back
the satellite inputs of the production models: Chl from the OC4 band ratio, IOPs from
the quasi-analytical algorithm (QAA v6) and Kd(490) from the QAA IOPs with Lee et al.
(2005). Used to propagate Rrs uncertainty into correlated input errors.

    rrs = g0 u + g1 u^2,  u = bb / (a + bb)       (Gordon et al. 1988; Lee et al. 2002)
    Rrs = 0.52 rrs / (1 - 1.7 rrs)                 (above / below surface)
    Chl = 10^(a0 + a1 R + a2 R^2 + a3 R^3 + a4 R^4)
    R   = log10(max(Rrs443, Rrs490, Rrs510) / Rrs555)

The QAA here uses 555 nm as reference band. The 670 nm branch for turbid water
(Rrs(670) >= 0.0015 sr-1) is not implemented.

References
----------
Lee, Z., Carder, K. L. and Arnone, R. A. (2002). Deriving inherent optical properties
from water color: a multiband quasi-analytical algorithm for optically deep waters.
Applied Optics, 41, 5755-5772 (QAA v6 update, IOCCG 2014).

O'Reilly, J. E. et al. (2000). Ocean color chlorophyll a algorithms for SeaWiFS, OC2,
and OC4: version 4. SeaWiFS Postlaunch Calibration and Validation Analyses, Part 3.
"""
import numpy as np

from . import attenuation, case1, water

BANDS = np.array([412.0, 443.0, 490.0, 510.0, 555.0, 670.0])
G0, G1 = 0.089, 0.1245
OC4_COEF = (0.3272, -2.9940, 2.7218, -1.2259, -0.5683)


def _water(bands):
    """Pure-water absorption and backscattering at the bands.

    Parameters
    ----------
    bands : ndarray
        Wavelengths [nm].

    Returns
    -------
    aw, bbw : ndarray
        Absorption and backscattering of pure water [m-1].
    """
    return water.calc_aw(bands), water.calc_bw(bands) / 2


def rrs_forward(chl, bands=BANDS):
    """Remote-sensing reflectance of Case-1 water.

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    bands : ndarray, optional
        Wavelengths [nm]. Default `BANDS`.

    Returns
    -------
    ndarray
        Rrs just above the surface [sr-1].
    """
    io = case1.iops(chl, bands)
    u = io["bb"] / (io["a"] + io["bb"])
    rrs = G0 * u + G1 * u ** 2
    return 0.52 * rrs / (1 - 1.7 * rrs)


def oc4(Rrs, coef=OC4_COEF):
    """Chl from the OC4 maximum band ratio.

    Parameters
    ----------
    Rrs : ndarray
        Rrs at `BANDS` [sr-1].
    coef : tuple of float, optional
        Polynomial coefficients. Default OC4 v6 (SeaWiFS).

    Returns
    -------
    float
        Chl [mg m-3].
    """
    R = np.log10(max(Rrs[1], Rrs[2], Rrs[3]) / Rrs[4])
    return 10 ** sum(c * R ** k for k, c in enumerate(coef))


def qaa(Rrs, bands=BANDS):
    """IOPs from Rrs with the quasi-analytical algorithm (v6, 555 nm reference).

    Parameters
    ----------
    Rrs : ndarray
        Rrs at `bands` [sr-1]; `bands` must be 412, 443, 490, 510, 555 and 670 nm.
    bands : ndarray, optional
        Wavelengths [nm]. Default `BANDS`.

    Returns
    -------
    dict
        ``a`` and ``bb`` at the bands [m-1], ``bbp443``, ``aph443`` and ``adg443``
        [m-1], and the backscatter slope ``eta``.
    """
    aw, bbw = _water(bands)
    rrs = Rrs / (0.52 + 1.7 * Rrs)
    u = (-G0 + np.sqrt(G0 ** 2 + 4 * G1 * rrs)) / (2 * G1)
    r412, r443, r490, r510, r555, r670 = rrs
    chi = np.log10((r443 + r490) / (r555 + 5 * r670 / r490 * r670))
    a555 = aw[4] + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi ** 2)
    bbp555 = u[4] * a555 / (1 - u[4]) - bbw[4]
    eta = 2.0 * (1 - 1.2 * np.exp(-0.9 * r443 / r555))
    bbp = bbp555 * (555 / bands) ** eta
    a = (1 - u) * (bbw + bbp) / u
    zeta = 0.74 + 0.2 / (0.8 + r443 / r555)
    S = 0.015 + 0.002 / (0.6 + r443 / r555)
    xi = np.exp(S * (442.5 - 415.5))
    adg443 = ((a[0] - zeta * a[1]) - (aw[0] - zeta * aw[1])) / (xi - zeta)
    aph443 = a[1] - adg443 - aw[1]
    return dict(a=a, bb=bbw + bbp, bbp443=bbp[1], aph443=aph443, adg443=adg443, eta=eta)


def retrieve(Rrs, solzen=30.0):
    """All satellite inputs of the production models from one Rrs spectrum.

    Parameters
    ----------
    Rrs : ndarray
        Rrs at `BANDS` [sr-1].
    solzen : float, optional
        Solar zenith angle for Kd(490) [degrees]. Default 30.

    Returns
    -------
    dict
        ``chl`` (OC4) [mg m-3], ``aph``, ``adg`` and ``bbp`` at 443 nm (QAA) [m-1] and
        ``kd490`` (Lee et al. 2005 from the QAA IOPs) [m-1].
    """
    q = qaa(Rrs)
    kd = attenuation.kd_lee2005(q["a"][2], q["bb"][2], solzen)
    return dict(chl=float(oc4(Rrs)), aph=float(q["aph443"]), adg=float(q["adg443"]),
                bbp=float(q["bbp443"]), kd490=float(np.asarray(kd).ravel()[0]))
