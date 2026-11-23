"""Primary production models, one module per model.

Chl x P-I curve
    psm (Platt & Sathyendranath 1988; Kulk et al. 2020), vgpm, kameda05, drpp,
    son05, kosc_vgpm (YSVGPM), asaoka20, dierssen00, howard_yoder (and the Carr 2002
    variant), balch92, kahru09 (VGPM-CAL), brewin17 (size classes; with the
    Curran 2018 shelf version), asanuma, hoepffner94 (JRC, Mauritanian upwelling),
    tripathy12 (Ariake Bay).
Chl only
    eppley85 (Eppley et al. 1985; Berger 1989), hill13 (ArcPP).
Chl x absorbed light
    morel91, morel_berthon89, uitz10, belanger13, smyth05, globcolour (CMEMS /
    Copernicus-GlobColour).
Absorption x quantum yield
    kiefer_mitchell, marra03, ondrusek01, abpm, zoffoli18, cafe, wrm, hirawake,
    hirata09, goci_abpm, barnes14 (absorption at 665 nm), ma14.
Carbon x growth rate
    arrigo08 (with arrigo98), cbpm05, cbpm (CbPM2), arteaga16, fox22 (with fox20).

The geostationary (GOCI) models are goci_abpm, asaoka20, son05 and kosc_vgpm.
Relationships shared between models live in the other subpackages.
"""
from . import (  # noqa: F401
               abpm,
               arrigo08,
               arteaga16,
               asanuma,
               asaoka20,
               balch92,
               barnes14,
               belanger13,
               brewin17,
               cafe,
               cbpm,
               cbpm05,
               dierssen00,
               drpp,
               eppley85,
               fox22,
               globcolour,
               goci_abpm,
               hill13,
               hirata09,
               hirawake,
               hoepffner94,
               howard_yoder,
               kahru09,
               kameda05,
               kiefer_mitchell,
               kosc_vgpm,
               ma14,
               marra03,
               morel91,
               morel_berthon89,
               ondrusek01,
               psm,
               smyth05,
               son05,
               tripathy12,
               uitz10,
               vgpm,
               wrm,
               zoffoli18,
)
