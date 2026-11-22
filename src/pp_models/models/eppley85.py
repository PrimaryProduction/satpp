"""Chl-only empirical production model (Eppley et al. 1985; Berger 1989).

The simplest satellite production model, and the reference point of the PPARR round
robins (Carr et al. 2006, model #1; Saba et al. 2011, model 1). Column production is a
power law in surface Chl, with no light, temperature, mixing or depth in the equation:

    Eppley et al. (1985)   log10(NPP) = 3.0   + 0.5   log10(Chl)   NPP = 1000  Chl^0.5
    Berger (1989)          log10(NPP) = 2.793 + 0.559 log10(Chl)   NPP = 620.9 Chl^0.559

Eppley, R. W., Stewart, E., Abbott, M. R. & Heyman, U. (1985). Estimating ocean primary
production from satellite chlorophyll. Introduction to regional differences and
statistics for the Southern California Bight. J. Plankton Res. 7, 57-70.
Berger, W. H. (1989). Global maps of ocean productivity. In Productivity of the Ocean:
Present and Past, Wiley, 429-455. As given in the SeaWiFS PP algorithm report
(Falkowski et al. 1998, NASA TM-1998-104566 vol. 42, section 2.2.1.1).

Units: Chl mg m-3. Returns mg C m-2 d-1.
"""
import numpy as np

COEFFS = {"eppley85": (3.0, 0.5), "berger89": (2.793, 0.559)}


def eppley85(chl, version="eppley85", full_output=False):
    """Daily column NPP from surface Chl alone.

    ``log10(NPP) = a + b log10(Chl)``.

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].
    version : {'eppley85', 'berger89'}, optional
        Coefficients of Eppley et al. (1985), a = 3.0 and b = 0.5 (default), or the
        refit of Berger (1989), a = 2.793 and b = 0.559.
    full_output : bool, optional
        Return a dict with ``NPP``, ``a`` and ``b`` instead of NPP alone.

    Returns
    -------
    float, ndarray or dict
        Daily NPP [mg C m-2 d-1].
    """
    a, b = COEFFS[version]
    chl = np.asarray(chl, float)
    npp = 10.0 ** (a + b * np.log10(chl))
    npp = float(npp) if npp.ndim == 0 else npp
    if not full_output:
        return npp
    return dict(NPP=npp, a=a, b=b)
