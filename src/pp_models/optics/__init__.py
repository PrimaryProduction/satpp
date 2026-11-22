"""Optical properties of seawater and its constituents.

Modules
-------
water
    Pure (sea)water absorption and scattering.
cdom
    CDOM and detritus absorption.
phytoplankton
    Phytoplankton absorption (size classes, Bricaud 1998, Lee 1998).
case1
    Case-1 IOPs and GIOP-style inputs derived from Chl.
attenuation
    Diffuse attenuation coefficients (Lee, Morel, Austin & Petzold, Secchi).
euphotic
    Euphotic depth from Chl.
retrieval
    Forward Rrs, OC4 Chl, QAA IOPs and Kd(490) from Rrs.
"""
from . import (  # noqa: F401
    attenuation,
    case1,
    cdom,
    euphotic,
    phytoplankton,
    retrieval,
    water,
)
