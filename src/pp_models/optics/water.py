
"""Pure (sea)water optical properties.

The PSM tables (61 bands, ``config.wavelengths``) give absorption (Pope & Fry
1997), scattering and Raman scattering; `all` bundles them with the CDOM shape.
The OSU/CAFE 10 nm Pope & Fry table and the Zhang, Hu & He (2009) seawater
scattering are used by the satellite models.
"""
import numpy as np

from .. import config
from .cdom import calc_ay

# Scattering coefficients of pure seawater

bw500 = 0.00288  # Scattering coefficient of pure sea-water at 500nm
br488 = 0.00027

def all(wavelengths=None):
    """Water and CDOM spectra used by the PSM bio-optics.

    Parameters
    ----------
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.

    Returns
    -------
    dict
        ``ay`` CDOM shape, ``bbr`` Raman scattering, ``bw`` water scattering,
        ``aw`` water absorption [m-1] and ``d_lambda`` band widths [nm].
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    return dict(
        ay = calc_ay(wavelengths),
        bbr = calc_bbr(wavelengths),
        bw = calc_bw(wavelengths),
        aw = calc_aw(wavelengths),
        d_lambda = np.append(np.diff(wavelengths), np.diff(wavelengths)[-1]))

def calc_bw(wavelengths=None):
    """Scattering by pure seawater, ``0.00288 (l / 500)^-4.3``.

    Parameters
    ----------
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.

    Returns
    -------
    ndarray
        Scattering coefficient [m-1].
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    bw = bw500 * (wavelengths / 500.) ** -4.3
    return bw

def calc_bbr(wavelengths=None):
    """Raman scattering in pure seawater.

    Parameters
    ----------
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.

    Returns
    -------
    ndarray
        Raman backscattering coefficient [m-1], ``0.5 * 0.00027 (l / 488)^-5.3``.
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    bbr = 0.5 * br488 * (wavelengths/ 488.) ** -5.3
    return bbr

def calc_aw(wavelengths=None):
    """Absorption by pure water (Pope & Fry 1997) on the PSM grid.

    Parameters
    ----------
    wavelengths : ndarray, optional
        Wavelengths [nm]; the table is interpolated when given.

    Returns
    -------
    ndarray
        Absorption coefficient [m-1].

    References
    ----------
    Pope, R. M. & Fry, E. S. (1997). Absorption spectrum (380-700 nm) of pure water.
    II. Integrating cavity measurements. Applied Optics, 36, 8710-8723.
    """
    aw = np.asarray(
        [0.00663, 0.00530, 0.00473, 0.00444, 0.00454, 0.00478, 0.00495, 0.00530,
         0.00635, 0.00751, 0.00922, 0.00962, 0.00979, 0.01011, 0.0106,  0.0114,
         0.0127,  0.0136,  0.0150,  0.0173,  0.0204,  0.0256,  0.0325,  0.0396,
         0.0409,  0.0417,  0.0434,  0.0452,  0.0474,  0.0511,  0.0565,  0.0596,
         0.0619,  0.0642,  0.0695,  0.0772,  0.0896,  0.1100,  0.1351,  0.1672,
         0.2224,  0.2577,  0.2644,  0.2678,  0.2755,  0.2834,  0.2916,  0.3012,
         0.3108,  0.325,   0.340,   0.371,   0.410,   0.429,   0.439,   0.448,
         0.465,   0.486,   0.516,   0.559,   0.624])
    if wavelengths is None:
        return aw
    else:
        return np.interp(wavelengths, config.phyto_wl, aw)



# --------------------------------------------------------------------------------------
# 10 nm tables and seawater scattering used by the satellite models (OSU / CAFE C code)
# --------------------------------------------------------------------------------------
WAVELENGTHS_10NM = np.arange(400, 701, 10.0)

# Pure water absorption [m-1] (Pope & Fry 1997), as in opp_cafe.c
AW_10NM = np.array([0.00663, 0.00473, 0.00454, 0.00495, 0.00635, 0.00922, 0.00979,
                    0.0106, 0.0127, 0.015, 0.0204, 0.0325, 0.0409, 0.0434, 0.0474,
                    0.0565, 0.0619, 0.0695, 0.0896, 0.1351, 0.2224, 0.2644, 0.2755,
                    0.2916, 0.3108, 0.34, 0.41, 0.439, 0.465, 0.516, 0.624])
SALINITY = 32.5   # default salinity for pure-seawater backscatter (CAFE paper and code)


def aw_10nm(wavelengths=WAVELENGTHS_10NM):
    """Absorption by pure water from the 10 nm OSU/CAFE table.

    Parameters
    ----------
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.

    Returns
    -------
    ndarray
        Absorption coefficient [m-1].
    """
    return np.interp(wavelengths, WAVELENGTHS_10NM, AW_10NM)


def betasw_ZHH2009(lam, S=SALINITY, Tc=20.0):
    """Total scattering by pure seawater (Zhang, Hu & He 2009).

    Backscattering is half of the returned value.

    Parameters
    ----------
    lam : array_like
        Wavelengths [nm].
    S : float, optional
        Salinity. Default 32.5 (as in CAFE).
    Tc : float, optional
        Temperature [degrees C]. Default 20.

    Returns
    -------
    ndarray
        Total scattering coefficient [m-1].
    """
    Na = 6.0221417930e23   # Avogadro constant [mol-1]
    Kbz = 1.3806503e-23    # Boltzmann constant [J K-1]
    Tk = Tc + 273.15       # absolute temperature [K]
    M0 = 18e-3             # molecular weight of water [kg mol-1]
    delta = 0.039          # depolarization ratio
    lam = np.asarray(lam, dtype=float)
    n_air = 1.0 + (5792105.0 / (238.0185 - 1 / (lam / 1e3) ** 2)
                   + 167917.0 / (57.362 - 1 / (lam / 1e3) ** 2)) / 1e8
    n0, n1, n2, n3, n4 = 1.31405, 1.779e-4, -1.05e-6, 1.6e-8, -2.02e-6
    n5, n6, n7, n8, n9 = 15.868, 0.01155, -0.00423, -4382, 1.1455e6
    nsw = (n0 + (n1 + n2 * Tc + n3 * Tc ** 2) * S + n4 * Tc ** 2
           + (n5 + n6 * S + n7 * Tc) / lam + n8 / lam ** 2 + n9 / lam ** 3) * n_air
    dnswds = (n1 + n2 * Tc + n3 * Tc ** 2 + n6 / lam) * n_air
    kw = (19652.21 + 148.4206 * Tc - 2.327105 * Tc ** 2 + 1.360477e-2 * Tc ** 3
          - 5.155288e-5 * Tc ** 4)
    g0 = 54.6746 - 0.603459 * Tc + 1.09987e-2 * Tc ** 2 - 6.167e-5 * Tc ** 3
    g1 = 7.944e-2 + 1.6483e-2 * Tc - 5.3009e-4 * Tc ** 2
    IsoComp = 1 / (kw + g0 * S + g1 * S ** 1.5) * 1e-5
    rho = (999.842594 + 6.793952e-2 * Tc - 9.09529e-3 * Tc ** 2 + 1.001685e-4 * Tc ** 3
           - 1.120083e-6 * Tc ** 4 + 6.536332e-9 * Tc ** 5)
    rho += ((8.24493e-1 - 4.0899e-3 * Tc + 7.6438e-5 * Tc ** 2 - 8.2467e-7 * Tc ** 3
             + 5.3875e-9 * Tc ** 4) * S
            + (-5.72466e-3 + 1.02270e-4 * Tc - 1.6546e-6 * Tc ** 2) * S ** 1.5
            + 4.8314e-4 * S ** 2)
    dlnawds = ((-5.58651e-4 + 2.40452e-7 * Tc - 3.12165e-9 * Tc ** 2
                + 2.40808e-11 * Tc ** 3)
               + 1.5 * (1.79613e-5 - 9.9422e-8 * Tc + 2.08919e-9 * Tc ** 2
                        - 1.39872e-11 * Tc ** 3) * S ** 0.5
               + 2 * (-2.31065e-6 - 1.37674e-9 * Tc - 1.93316e-11 * Tc ** 2) * S)
    n2w = nsw ** 2
    DFRI = (n2w - 1) * (1 + (2 / 3) * (n2w + 2) * (nsw / 3 - (1 / 3) / nsw) ** 2)
    beta_df = (np.pi ** 2 / 2 * (lam * 1e-9) ** -4 * Kbz * Tk * IsoComp * DFRI ** 2
               * (6 + 6 * delta) / (6 - 7 * delta))
    flu_con = S * M0 * dnswds ** 2 / rho / (-dlnawds) / Na
    beta_cf = (2 * np.pi ** 2 * (lam * 1e-9) ** -4 * nsw ** 2 * flu_con
               * (6 + 6 * delta) / (6 - 7 * delta))
    return 8 * np.pi / 3 * (beta_df + beta_cf) * (2 + delta) / (1 + delta)
