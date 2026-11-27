"""Diffuse attenuation coefficients.

Functions
---------
kd_lee2005, kd_lee2013
    Kd(l) from IOPs and the solar zenith angle (Lee et al. 2005, 2013).
kdpar_morel2007
    K_PAR from Kd(490) (Morel et al. 2007).
kd_morel_maritorena2001
    Kd(l) = Kw + X Chl^e on nine bands (Morel & Maritorena 2001).
kd490_morel_maritorena2001
    Kd(490) from Chl.
austin_petzold_1986
    Kd(l) scaled from Kd(490) (Austin & Petzold 1986).
kd_from_secchi
    K_PAR = 1.44 / Secchi depth (Holmes 1970; Kirk 1994).
"""
import numpy as np


def kd_lee2005(a, bb, solzen_deg):
    """Diffuse attenuation from IOPs (Lee et al. 2005).

    ``Kd = (1 + 0.005 theta) a + 4.18 (1 - 0.52 exp(-10.8 a)) bb``.

    Parameters
    ----------
    a : array_like
        Total absorption [m-1].
    bb : array_like
        Total backscattering [m-1].
    solzen_deg : float
        Solar zenith angle [degrees].

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    m0 = abs(1 + 0.005 * solzen_deg)
    return m0 * a + 4.18 * (1 - 0.52 * np.exp(-10.8 * a)) * bb


def kd_lee2013(a, bb, bbw, solzen_deg):
    """Diffuse attenuation from IOPs (Lee et al. 2013).

    Separates water and particle backscattering.

    Parameters
    ----------
    a : array_like
        Total absorption [m-1].
    bb : array_like
        Total backscattering [m-1].
    bbw : array_like
        Backscattering by water [m-1].
    solzen_deg : float
        Solar zenith angle [degrees].

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    return ((1 + 0.005 * solzen_deg) * a
            + (1 - 0.265 * bbw / bb) * 4.259 * (1 - 0.52 * np.exp(-10.8 * a)) * bb)


def kdpar_morel2007(kd490):
    """K_PAR from Kd(490) (Morel et al. 2007, Eq. 9').

    Parameters
    ----------
    kd490 : float or array_like
        Kd(490) [m-1].

    Returns
    -------
    float or ndarray
        K_PAR [m-1].
    """
    return 0.0665 + 0.874 * kd490 - 0.00121 / kd490


# Morel & Maritorena (2001): Kd = Kw + X * Chl**e, at the nine CbPM bands
MM01_WL = np.array([400, 412, 443, 490, 510, 555, 625, 670, 700], dtype=float)
MM01_X = np.array([.11748, .122858, .107212, .07242, .05943,
                   .03996, .04000, .05150, .03000])
MM01_E = np.array([.64358, .653270, .673358, .68955, .68567,
                   .64204, .64700, .69500, .60000])
MM01_KW = np.array([.01042, .007932, .009480, .01660, .03385,
                    .06053, .28400, .43946, .62438])


def kd_morel_maritorena2001(chl):
    """Kd at nine bands from Chl (Morel & Maritorena 2001).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].

    Returns
    -------
    ndarray
        Kd [m-1] at ``MM01_WL``, shape ``chl.shape + (9,)``.
    """
    return MM01_KW + MM01_X * np.asarray(chl, float)[..., None] ** MM01_E


def kd490_morel_maritorena2001(chl):
    """Kd(490) from Chl (Morel & Maritorena 2001).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].

    Returns
    -------
    float or ndarray
        Kd(490) [m-1].
    """
    return MM01_KW[3] + MM01_X[3] * chl ** MM01_E[3]


# Austin & Petzold (1986)
AP_WAVE = np.arange(350, 701, 10, dtype=float)
AP_M = np.array([2.1442, 2.0504, 1.9610, 1.8772, 1.8009, 1.7383, 1.7591, 1.6974,
                 1.6108, 1.5169, 1.4158, 1.3077, 1.1982, 1.0955, 1.0000, 0.9118,
                 0.8310, 0.7578, 0.6924, 0.6350, 0.5860, 0.5457, 0.5146, 0.4935,
                 0.4840, 0.4903, 0.5090, 0.5380, 0.6231, 0.7001, 0.7300, 0.7301,
                 0.7008, 0.6245, 0.4901, 0.2891])
AP_KDW = np.array([0.0510, 0.0405, 0.0331, 0.0278, 0.0242, 0.0217, 0.0200, 0.0189,
                   0.0182, 0.0178, 0.0176, 0.0176, 0.0179, 0.0193, 0.0224, 0.0280,
                   0.0369, 0.0498, 0.0526, 0.0577, 0.0640, 0.0723, 0.0842, 0.1065,
                   0.1578, 0.2409, 0.2892, 0.3124, 0.3296, 0.3290, 0.3559, 0.4105,
                   0.4278, 0.4521, 0.5116, 0.6514])


def austin_petzold_1986(lam, k490):
    """Spectral Kd scaled from Kd(490) (Austin & Petzold 1986).

    Parameters
    ----------
    lam : array_like
        Wavelengths [nm], 350-700.
    k490 : float
        Kd(490) [m-1].

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    M = np.interp(lam, AP_WAVE, AP_M)
    Kdw = np.interp(lam, AP_WAVE, AP_KDW)
    return M / AP_M[14] * (k490 - AP_KDW[14]) + Kdw


def kd_from_secchi(sd):
    """K_PAR from Secchi depth, ``1.44 / SD`` (Holmes 1970; Kirk 1994).

    Parameters
    ----------
    sd : float or array_like
        Secchi depth [m].

    Returns
    -------
    float or ndarray
        K_PAR [m-1].
    """
    return 1.44 / np.asarray(sd, float)
