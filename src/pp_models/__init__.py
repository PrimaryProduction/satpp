"""
pp_models: satellite primary production models.

Subpackages
-----------
astronomy    solar geometry and day length
light        surface irradiance, its daily course and propagation with depth
optics       water, CDOM and phytoplankton optics, Case-1 IOPs, attenuation, euphotic depth
chlorophyll  vertical Chl profiles and phytoplankton size classes
physiology   P-I curves, quantum yield, photoacclimation, temperature dependence
models       one module per primary production model
diagnostics  tools that run several models side by side
hybrid       mix-and-match of optics, light and physiology from PSM, CAFE, AbPM and WRM

config and units hold the default grids and unit conversions.
"""
__version__ = "0.2.0"
