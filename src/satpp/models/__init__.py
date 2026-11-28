"""Primary production models, one module per model.

Each model function is available directly from this package::

    from satpp.models import vgpm, cafe
    vgpm(40.0, 0.5, 15.0, 45.0, 150)

The function shadows the module of the same name, so the helpers and constants of
a model are imported from its module, e.g.
``from satpp.models.vgpm import pbopt``. (``import satpp.models.vgpm as m`` gives
the function, not the module.)

Chl x P-I curve
    psm (Platt & Sathyendranath 1988; Kulk et al. 2020; `psm.daily`), vgpm,
    kameda05, drpp, son05, kosc_vgpm (YSVGPM), asaoka20, dierssen00, howard_yoder
    (and the Carr 2002 variant), balch92, kahru09 (VGPM-CAL), brewin17 (size
    classes) and curran18 (its shelf version), asanuma, hoepffner94 (JRC,
    Mauritanian upwelling), tripathy12 (Ariake Bay).
Chl only
    eppley85 (Eppley et al. 1985; Berger 1989), hill13 (ArcPP).
Chl x absorbed light
    morel91, morel_berthon89, uitz10, belanger13, smyth05, globcolour (CMEMS /
    Copernicus-GlobColour).
Absorption x quantum yield
    kiefer_mitchell, marra03, ondrusek01, abpm, zoffoli18, cafe, wrm, hirawake,
    hirata09, goci_abpm, barnes14 (absorption at 665 nm), ma14.
Carbon x growth rate
    arrigo08 and arrigo98 (module `arrigo08`), cbpm05, cbpm2 (module `cbpm`),
    arteaga16, fox20 and fox22 (module `fox22`).

The geostationary (GOCI) models are goci_abpm, asaoka20, son05 and kosc_vgpm.
Relationships shared between models live in the other subpackages.
"""
from .abpm import abpm
from .arrigo08 import arrigo08, arrigo98
from .arteaga16 import arteaga16
from .asanuma import asanuma
from .asaoka20 import asaoka20
from .balch92 import balch92
from .barnes14 import barnes14
from .belanger13 import belanger13
from .brewin17 import brewin17, curran18
from .cafe import cafe
from .cbpm import cbpm2
from .cbpm05 import cbpm05
from .dierssen00 import dierssen00
from .drpp import drpp
from .eppley85 import eppley85
from .fox22 import fox20, fox22
from .globcolour import globcolour
from .goci_abpm import goci_abpm
from .hill13 import hill13
from .hirata09 import hirata09
from .hirawake import hirawake
from .hoepffner94 import hoepffner94
from .howard_yoder import howard_yoder
from .kahru09 import kahru09
from .kameda05 import kameda05
from .kiefer_mitchell import kiefer_mitchell
from .kosc_vgpm import kosc_vgpm
from .ma14 import ma14
from .marra03 import marra03
from .morel91 import morel91
from .morel_berthon89 import morel_berthon89
from .ondrusek01 import ondrusek01
from .psm import daily as psm
from .smyth05 import smyth05
from .son05 import son05
from .tripathy12 import tripathy12
from .uitz10 import uitz10
from .vgpm import vgpm
from .wrm import wrm
from .zoffoli18 import zoffoli18

__all__ = [
    "abpm", "arrigo08", "arrigo98", "arteaga16", "asanuma", "asaoka20", "balch92",
    "barnes14", "belanger13", "brewin17", "cafe", "cbpm05", "cbpm2", "curran18",
    "dierssen00", "drpp", "eppley85", "fox20", "fox22", "globcolour", "goci_abpm",
    "hill13", "hirata09", "hirawake", "hoepffner94", "howard_yoder", "kahru09",
    "kameda05", "kiefer_mitchell", "kosc_vgpm", "ma14", "marra03", "morel91",
    "morel_berthon89", "ondrusek01", "psm", "smyth05", "son05", "tripathy12",
    "uitz10", "vgpm", "wrm", "zoffoli18",
]
