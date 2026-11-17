"""
Quantum yield of carbon fixation as a function of light.

kiefer_mitchell   phi = phi_m K / (K + E) [* exp(-nu E)]   (Kiefer & Mitchell 1983; the
                  photoinhibition factor is the AbPM form of Wu et al. 2024)
tanh_yield        phi = phi_m tanh(K / E)  (the yield implied by a tanh P-E curve)

E and K must share units (the models use daily, hourly or instantaneous light).
"""
import numpy as np


def kiefer_mitchell(E, phi_m, K, nu=0.0):
    E = np.asarray(E, float)
    phi = phi_m * K / (K + E)
    return phi * np.exp(-nu * E) if nu else phi


def tanh_yield(E, phi_m, K):
    return phi_m * np.tanh(K / np.maximum(np.asarray(E, float), 1e-12))
