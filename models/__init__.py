"""
Primary production models.

PSM (Platt-Sathyendranath; Kulk et al. 2020): config, chlorophyll, absorption, size_fraction,
    scatter, irradiance, daylight, surface_light, light_profile, pp_profile
CAFE (Silsbe et al. 2016):                 cafe
AbPM (Lee et al. 1996; Wu et al. 2024):     abpm
WRM / WRMe (Mili, Lohrenz et al. 2026):     wrm
CbPM2 (Westberry et al. 2008):              cbpm
Morel (1991) / Antoine & Morel (1996):     morel91
Arrigo et al. (2008):                      arrigo08
Marra, Ho & Trees (2003):                  marra03
VGPM (Behrenfeld & Falkowski 1997):        vgpm
DRPP (Sundararaman & Shanmugam 2023):      drpp
Kiefer & Mitchell (1983):                  kiefer_mitchell
CbPM (Behrenfeld et al. 2005):             cbpm05
Uitz et al. (2010):                        uitz10
Belanger et al. (2013):                    belanger13
Hirawake et al. (2011), GCOM-C version:    hirawake
Zoffoli et al. (2018):                     zoffoli18
Arteaga et al. (2016):                     arteaga16
Hirata et al. (2009), surface only:        hirata09
Kameda & Ishizaka (2005):                  kameda05
Ondrusek et al. (2001):                    ondrusek01
Noon light fields of every model (for light_attenuation.ipynb):  light_fields
Geostationary (GOCI) models:
  Wu et al. (2022) diurnal AbPM:           goci_abpm
  Asaoka et al. (2020) Hiroshima Bay:      asaoka20
  Son et al. (2005) Yellow Sea:            son05
  Regional VGPM family (YSVGPM, KI):       kosc_vgpm
Shared helpers for the catalogue modules:  common

One notebook per model lives in ../model_notebooks (geostationary models in
../model_notebooks/geostationary); hybrid.py at the repository root combines
the PSM, CAFE, AbPM and WRM components.
"""
