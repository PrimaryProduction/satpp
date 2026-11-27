"""Absorption by CDOM and detritus."""
import numpy as np

from .. import config


def calc_ay(wavelengths=None):
    """Normalised CDOM absorption shape used by the PSM.

    Parameters
    ----------
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.

    Returns
    -------
    ndarray
        ``exp(-0.014 (l - 440))``, equal to 1 at 440 nm.
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    ay = np.exp(-0.014 * (wavelengths - 440))
    return ay


def adg_spectrum(adg_443, wavelengths, slope=0.015, ref=443.0):
    """Absorption by CDOM and detritus from its value at a reference wavelength.

    Parameters
    ----------
    adg_443 : float
        Absorption at `ref` [m-1].
    wavelengths : array_like
        Wavelengths [nm].
    slope : float, optional
        Exponential spectral slope [nm-1]. Default 0.015.
    ref : float, optional
        Reference wavelength [nm]. Default 443.

    Returns
    -------
    ndarray
        Absorption coefficient [m-1].
    """
    return adg_443 * np.exp(-slope * (np.asarray(wavelengths, float) - ref))
