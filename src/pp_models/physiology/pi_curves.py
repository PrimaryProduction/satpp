"""
Photosynthesis-irradiance curves, P(E) for given initial slope alpha and maximum Pm.

exponential  Pm [1 - exp(-alpha E / Pm)]                    (Webb et al. 1974; Platt et al. 1980 without inhibition)
smith        alpha E / sqrt(1 + (alpha E / Pm)^2)          (Smith 1936)
tanh         Pm tanh(alpha E / Pm)                          (Jassby & Platt 1976)
"""
import numpy as np


def exponential(E, alpha, pm):
    return pm * (1 - np.exp(-alpha * np.asarray(E, float) / pm))


def smith(E, alpha, pm):
    aE = alpha * np.asarray(E, float)
    return aE / np.sqrt(1 + (aE / pm) ** 2)


def tanh(E, alpha, pm):
    return pm * np.tanh(alpha * np.asarray(E, float) / pm)
