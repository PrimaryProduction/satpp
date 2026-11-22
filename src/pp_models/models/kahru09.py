"""VGPM calibrated to the California Current (Kahru et al. 2009).

Kahru, Kudela, Manzano-Sarabia & Mitchell (2009, JGR 114, C02004) compared five
satellite models with the CalCOFI 14C archive and adjusted the best of them, the VGPM,
by removing its mean bias in log space ("VGPM-CAL"). The model is used for the
California Current productivity products of the Scripps Photobiology Group:

    VGPM-CAL = 10^(log10(VGPM) - 0.1924) = 0.642 VGPM

The paper prints "10^(LOG10(VGPM)) - 0.1924", which taken literally subtracts 0.1924
mg C m-2 d-1; the text ("the mean bias in log-log space is removed") shows that the
offset belongs inside the power of ten. The paper also states that the adjusted
regression has slope 1.0 against the in situ data, while the VGPM's slope is 0.662
(their Table 1); a constant offset in log space cannot change the slope, so that
statement cannot be reproduced from the published formula.

The CalCOFI comparison scaled in situ half-day (dawn-to-noon) incubations by 1.8 to
full-day net production.

Units: as `pp_models.models.vgpm`. Returns mg C m-2 d-1.
"""
from . import vgpm as _vgpm

LOG_OFFSET = -0.1924


def kahru09(PAR, chl, sst, lat, yd, full_output=False):
    """Daily NPP of VGPM-CAL.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    full_output : bool, optional
        Return the VGPM dict with ``NPP`` replaced and ``NPP_vgpm`` added.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1].
    """
    o = _vgpm.vgpm(PAR, chl, sst, lat, yd, full_output=True)
    npp = o["NPP"] * 10 ** LOG_OFFSET
    if not full_output:
        return npp
    return dict(o, NPP=npp, NPP_vgpm=o["NPP"])
