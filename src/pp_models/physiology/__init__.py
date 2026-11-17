"""Phytoplankton physiology shared between models.

Modules
-------
pi_curves
    Photosynthesis-irradiance curves (exponential, Smith, tanh).
quantum_yield
    Light dependence of the quantum yield (Kiefer & Mitchell 1983).
photoacclimation
    Ek' from mean light (Arrigo et al. 2008).
temperature
    Eppley-type maximum growth rate.
"""
from . import photoacclimation, pi_curves, quantum_yield, temperature  # noqa: F401
