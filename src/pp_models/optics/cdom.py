"""Absorption by CDOM and detritus."""
import numpy as np

from .. import config


def calc_ay(wavelengths=None):
    """Normalised CDOM absorption shape, exp(-0.014 (l - 440)) (PSM)."""
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    ay = np.exp(-0.014 * (wavelengths - 440))
    return ay


def adg_spectrum(adg_443, wavelengths, slope=0.015, ref=443.0):
    """CDOM + detritus absorption [m-1] from a(ref) with an exponential slope [nm-1]."""
    return adg_443 * np.exp(-slope * (np.asarray(wavelengths, float) - ref))
