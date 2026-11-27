"""Phytoplankton absorption.

Three parameterisations are provided.

* Size classes (PSM): Chl-specific absorption of pico-, nano- and
  microphytoplankton (Brewin et al. 2011, 2015) weighted by the Brewin et al.
  (2010) size fractions (`calc_ac`).
* Bricaud et al. (1998): ``a*(l) = A(l) Chl^(E(l) - 1)`` on the 10 nm OSU/CAFE
  grid (`bricaud_astar`).
* Lee et al. (1998): ``aph(l) = [a0(l) + a1(l) ln aph(440)] aph(440)``
  (`aph_spectrum_lee1998`).
"""
import numpy as np

from ..chlorophyll.size_classes import brewin as calc_psd
from ..config import phyto_wl

NANO  = np.asarray([0.01600000, 0.017600, 0.02426667, 0.0265625, 0.02776562, 0.02896875,
                    0.03017188, 0.031375, 0.03257812, 0.03241667, 0.03020833, 0.0280000,
                    0.03135000, 0.034700, 0.03242917, 0.03015833, 0.0278875, 0.02561667,
                    0.02326190, 0.02057143, 0.01788095, 0.01519048, 0.0125, 0.0114,
                    0.0103, 0.0093, 0.0083, 0.007125, 0.00595, 0.004775, 0.0036, 0.0024,
                    0.0017, 0.0007, 0.0005, 0.001325, 0.00215, 0.002975, 0.0038,
                    0.00390345, 0.0040069, 0.00411034, 0.00421379, 0.00431724,
                    0.00443333, 0.0046, 0.0057375, 0.006875, 0.0080125, 0.00915,
                    0.0102875, 0.011425, 0.0125625, 0.0137, 0.0199, 0.02020769,
                    0.02051538, 0.01826471, 0.01217647, 0.00608824, 0.])
PICO  = np.asarray([0.09572727, 0.1053, 0.11313333, 0.1197625, 0.12609063, 0.13241875,
                    0.13874687, 0.145075, 0.15140312, 0.15406667, 0.15123333, 0.1484,
                    0.1401, 0.1318, 0.12582083, 0.11984167, 0.1138625, 0.10788333,
                    0.1011, 0.0911, 0.0811, 0.0711, 0.0611, 0.0514, 0.0417, 0.0351,
                    0.0285, 0.025625, 0.02275, 0.019875, 0.017, 0.0155, 0.0136, 0.0131,
                    0.0122, 0.011525, 0.01085, 0.010175, 0.0095, 0.00982759, 0.01015517,
                    0.01048276, 0.01081034, 0.01113793, 0.01166667, 0.013, 0.014925,
                    0.01685, 0.018775, 0.0207, 0.022625, 0.02455, 0.026475, 0.0284,
                    0.0348, 0.03156923, 0.02833846, 0.02329412, 0.01552941, 0.00776471,
                    0])
MICRO = np.asarray([0.01518182, 0.0167, 0.01686667, 0.0176, 0.018475, 0.01935, 0.020225,
                    0.0211, 0.021975, 0.02213333, 0.02121667, 0.0203, 0.01925, 0.0182,
                    0.0173875, 0.016575, 0.0157625, 0.01495, 0.0141381, 0.01332857,
                    0.01251905, 0.01170952, 0.0109, 0.0101, 0.0093, 0.0087, 0.0081,
                    0.0075, 0.0069, 0.0063, 0.0057, 0.0049, 0.0043, 0.0038, 0.0037,
                    0.0038, 0.0039, 0.004, 0.0041, 0.00428966, 0.00447931, 0.00466897,
                    0.00485862, 0.00504828, 0.00526667, 0.0056, 0.0066125, 0.007625,
                    0.0086375, 0.00965, 0.0106625, 0.011675, 0.0126875, 0.0137, 0.0165,
                    0.01480769, 0.01311538, 0.01067647, 0.00711765, 0.00355882, 0.])



def calc_ac(chl, wavelengths=None, size_class="all"):
    """Phytoplankton absorption from Chl split into size classes.

    Parameters
    ----------
    chl : float or ndarray
        Chl [mg m-3]; an array gives one spectrum per element.
    wavelengths : ndarray, optional
        Wavelengths [nm]; the 5 nm tables are interpolated when given.
    size_class : {'all', 'pico', 'nano', 'micro'}, optional
        For scalar `chl`, the class to return. Default 'all'.

    Returns
    -------
    absorption : ndarray
        Absorption coefficient [m-1], shape ``chl.shape + (nl,)``.
    mean_absorption : ndarray or float
        Spectral mean of `absorption`.
    """
    pico_chl, nano_chl, micro_chl = calc_psd(chl)

    if wavelengths is not None:
        pico_abs  = np.interp(wavelengths, phyto_wl, PICO)
        nano_abs  = np.interp(wavelengths, phyto_wl, NANO)
        micro_abs = np.interp(wavelengths, phyto_wl, MICRO)
    else:
        pico_abs  = PICO
        nano_abs = NANO
        micro_abs = MICRO

    if np.iterable(chl):
        absorption = ((pico_abs  * pico_chl[...,None]) +
                      (nano_abs  * nano_chl[...,None]) +
                      (micro_abs * micro_chl[...,None]))
    else:
        if "n" in size_class.lower():
            absorption = nano_abs*nano_chl
        elif "m" in size_class.lower():
            absorption = micro_abs*micro_chl
        elif "p" in size_class.lower():
            absorption = pico_abs*pico_chl
        else:
            absorption = (pico_abs*pico_chl + nano_abs*nano_chl + micro_abs*micro_chl)

    mean_absorption = absorption.mean(axis=-1)
    return (absorption, np.squeeze(mean_absorption))




# --------------------------------------------------------------------------------------
# Bricaud et al. (1998), 10 nm grid as in the OSU/CAFE C code
# --------------------------------------------------------------------------------------
WAVELENGTHS_10NM = np.arange(400, 701, 10.0)
A_BRICAUD = np.array([0.0241, 0.0287, 0.0328, 0.0359, 0.0378, 0.0350, 0.0328, 0.0309,
                      0.0281, 0.0254, 0.0210, 0.0162, 0.0126, 0.0103, 0.0085, 0.0070,
                      0.0057, 0.0050, 0.0051, 0.0054, 0.0052, 0.0055, 0.0061, 0.0066,
                      0.0071, 0.0078, 0.0108, 0.0174, 0.0161, 0.0069, 0.0025])
E_BRICAUD = np.array([0.6877, 0.6834, 0.6664, 0.6478, 0.6266, 0.5993, 0.5961, 0.5970,
                      0.5890, 0.6074, 0.6529, 0.7212, 0.7939, 0.8500, 0.9036, 0.9312,
                      0.9345, 0.9298, 0.8933, 0.8589, 0.8410, 0.8548, 0.8704, 0.8638,
                      0.8524, 0.8155, 0.8233, 0.8138, 0.8284, 0.9255, 1.0286])


def bricaud_astar(chl, wavelengths=WAVELENGTHS_10NM):
    """Chl-specific phytoplankton absorption of Bricaud et al. (1998).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.

    Returns
    -------
    ndarray
        a*(l) [m2 (mg Chl)-1], shape ``chl.shape + (nl,)``.
    """
    A = np.interp(wavelengths, WAVELENGTHS_10NM, A_BRICAUD)
    E = np.interp(wavelengths, WAVELENGTHS_10NM, E_BRICAUD)
    return A * np.asarray(chl, float)[..., None] ** (E - 1)


# --------------------------------------------------------------------------------------
# Lee et al. (1998), Table 2
# --------------------------------------------------------------------------------------
LEE_WL = np.arange(390, 721, 10.0)
LEE_A0 = np.array([0.5813, 0.6843, 0.7782, 0.8637, 0.9603, 1.0, 0.9634, 0.9311, 0.8697,
                   0.789, 0.7558, 0.7333, 0.6911, 0.6327, 0.5681, 0.5046, 0.4262,
                   0.3433, 0.295, 0.2784, 0.2595, 0.2389, 0.2745, 0.3197, 0.3421,
                   0.3331, 0.3502, 0.561, 0.8435, 0.7485, 0.389, 0.136, 0.0545, 0.025])
LEE_A1 = np.array([0.0235, 0.0205, 0.0129, 0.006, 0.002, 0.0, 0.006, 0.0109, 0.0157,
                   0.0152, 0.0256, 0.0559, 0.0865, 0.0981, 0.0969, 0.09, 0.0781, 0.0659,
                   0.06, 0.0581, 0.054, 0.0495, 0.0578, 0.0674, 0.0718, 0.0685, 0.0713,
                   0.1128, 0.1595, 0.1388, 0.0812, 0.0317, 0.0128, 0.005])


def aph440_from_aph443(aph443):
    """Phytoplankton absorption at 440 nm from its value at 443 nm.

    Solves ``aph443 = [a0(443) + a1(443) ln P] P`` for ``P = aph(440)`` by
    fixed-point iteration.

    Parameters
    ----------
    aph443 : float
        Absorption at 443 nm [m-1].

    Returns
    -------
    float
        Absorption at 440 nm [m-1].
    """
    a0, a1 = np.interp(443, LEE_WL, LEE_A0), np.interp(443, LEE_WL, LEE_A1)
    P = aph443
    for _ in range(50):
        P = aph443 / (a0 + a1 * np.log(P))
    return P


def aph_spectrum_lee1998(aph443, wavelengths):
    """Phytoplankton absorption spectrum of Lee et al. (1998).

    Parameters
    ----------
    aph443 : float
        Absorption at 443 nm [m-1].
    wavelengths : array_like
        Wavelengths [nm].

    Returns
    -------
    ndarray
        Absorption coefficient [m-1], clipped at zero.
    """
    P = aph440_from_aph443(aph443)
    a0 = np.interp(wavelengths, LEE_WL, LEE_A0)
    a1 = np.interp(wavelengths, LEE_WL, LEE_A1)
    return np.maximum((a0 + a1 * np.log(P)) * P, 0.0)
