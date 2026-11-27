"""Quantum yield of carbon fixation as a function of light.

E and K must share units; the models use daily, hourly or instantaneous light.
"""
import numpy as np


def kiefer_mitchell(E, phi_m, K, nu=0.0):
    """Quantum yield of Kiefer & Mitchell (1983), optionally with photoinhibition.

    ``phi = phi_m K / (K + E) exp(-nu E)``; the photoinhibition factor is the AbPM
    form of Wu et al. (2024).

    Parameters
    ----------
    E : float or array_like
        Irradiance.
    phi_m : float
        Maximum quantum yield [mol C (mol photons)-1].
    K : float
        Irradiance at which the yield is halved, in the units of `E`.
    nu : float, optional
        Photoinhibition coefficient, in the inverse units of `E`. Default 0.

    Returns
    -------
    float or ndarray
        Quantum yield [mol C (mol photons)-1].
    """
    E = np.asarray(E, float)
    phi = phi_m * K / (K + E)
    return phi * np.exp(-nu * E) if nu else phi


def tanh_yield(E, phi_m, K):
    """Quantum yield implied by a tanh P-I curve, ``phi_m tanh(K / E)``.

    Parameters
    ----------
    E : float or array_like
        Irradiance.
    phi_m : float
        Maximum quantum yield [mol C (mol photons)-1].
    K : float
        Saturation irradiance, in the units of `E`.

    Returns
    -------
    float or ndarray
        Quantum yield [mol C (mol photons)-1].
    """
    return phi_m * np.tanh(K / np.maximum(np.asarray(E, float), 1e-12))
