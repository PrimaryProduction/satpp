"""Satellite primary production models.

Subpackages
-----------
astronomy
    Solar geometry and day length.
light
    Surface irradiance, its daily course and propagation with depth.
optics
    Water, CDOM and phytoplankton optics, Case-1 IOPs, attenuation, euphotic depth.
chlorophyll
    Vertical Chl profiles and phytoplankton size classes.
physiology
    P-I curves, quantum yield, photoacclimation and temperature dependence.
models
    One module per primary production model.
diagnostics
    Tools that run several models side by side.

Modules
-------
hybrid
    Mix-and-match of optics, light and physiology from PSM, CAFE, AbPM and WRM.
config
    Default wavelength and depth grids of the PSM.
units
    Unit conversions.
figure_settings
    Colormaps and colour limits shared by the figures.
"""
__version__ = "0.3.0"
