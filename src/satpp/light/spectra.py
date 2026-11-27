"""Spectral shape of surface PAR.

The ASTM G173 shape on 400-700 nm at 10 nm, as used by the OSU/CAFE C code.
"""
import numpy as np

WAVELENGTHS_10NM = np.arange(400, 701, 10.0)
# Spectral shape of PAR [nm-1] (ASTM G173), integrates to ~1 over 400-700 nm (OSU/CAFE C
# code)
PAR_SPECTRUM = np.array([0.00227, 0.00218, 0.00239, 0.00189, 0.00297, 0.00348, 0.00345,
                         0.00344, 0.00373, 0.00377, 0.00362, 0.00364, 0.00360, 0.00367,
                         0.00354, 0.00368, 0.00354, 0.00357, 0.00363, 0.00332, 0.00358,
                         0.00357, 0.00359, 0.00340, 0.00350, 0.00332, 0.00342, 0.00347,
                         0.00342, 0.00290, 0.00314])


def par_spectrum(wavelengths=WAVELENGTHS_10NM):
    """Normalised spectral shape of PAR.

    Parameters
    ----------
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.

    Returns
    -------
    ndarray
        Spectral shape [nm-1] that integrates to 1 over `wavelengths` (trapezoid rule).
    """
    s = np.interp(wavelengths, WAVELENGTHS_10NM, PAR_SPECTRUM)
    return s / np.trapezoid(s, wavelengths)
