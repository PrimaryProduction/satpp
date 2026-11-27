"""Photosynthesis-irradiance curves.

Each function returns P(E) for an initial slope alpha and a maximum Pm, in the
units those carry.
"""
import numpy as np


def exponential(E, alpha, pm):
    """Exponential P-I curve, ``Pm [1 - exp(-alpha E / Pm)]``.

    Webb et al. (1974); Platt et al. (1980) without photoinhibition.

    Parameters
    ----------
    E : float or array_like
        Irradiance.
    alpha : float
        Initial slope.
    pm : float
        Maximum rate.

    Returns
    -------
    float or ndarray
        Rate in the units of `pm`.
    """
    return pm * (1 - np.exp(-alpha * np.asarray(E, float) / pm))


def smith(E, alpha, pm):
    """Smith (1936) P-I curve, ``alpha E / sqrt(1 + (alpha E / Pm)^2)``.

    Parameters
    ----------
    E : float or array_like
        Irradiance.
    alpha : float
        Initial slope.
    pm : float
        Maximum rate.

    Returns
    -------
    float or ndarray
        Rate in the units of `pm`.
    """
    aE = alpha * np.asarray(E, float)
    return aE / np.sqrt(1 + (aE / pm) ** 2)


def tanh(E, alpha, pm):
    """Hyperbolic-tangent P-I curve, ``Pm tanh(alpha E / Pm)`` (Jassby & Platt 1976).

    Parameters
    ----------
    E : float or array_like
        Irradiance.
    alpha : float
        Initial slope.
    pm : float
        Maximum rate.

    Returns
    -------
    float or ndarray
        Rate in the units of `pm`.
    """
    return pm * np.tanh(alpha * np.asarray(E, float) / pm)
