"""Arctic biomass model ArcPP (Hill & Zimmerman 2010; Hill et al. 2013).

ArcPP was developed for the Chukchi Sea by Hill & Zimmerman (2010) and applied to the
whole Arctic Ocean by Hill et al. (2013). A volumetric production rate from surface
Chl is multiplied by an integration depth; there is no light or temperature:

    PP   = 10^(1.04 + 0.86 log10 Chl)          mg C m-3 d-1
    IPP  = PP z                                mg C m-2 d-1
    z    = min(MLD, Zeu),  Zeu = 4.6 / K(490)  (Hill et al. 2013, AO-wide estimates)

Hill et al. (2013) print the first line as IPP = (1.04 + 0.86 [log10 Chl]) z, without
the power of ten. Taken literally that gives 1 mg C m-3 d-1 at 1 mg Chl m-3 and
negative production below 0.06 mg m-3; their in situ fit for the same quantity,
log10 PP = 1.42 log10 Chl + 1.006, gives 10 at 1 mg m-3. The module reads the printed
equation as a log-log fit, consistent with the in situ data.

The paper integrates to four depths: Zeu, 1.2 optical depths (1.2 / K(490)), the MLD
and the shallower of MLD and Zeu. It used the last for its pan-Arctic estimates,
because the first two were uncorrelated with in situ data and the MLD can exceed
1000 m in the Nordic Seas. Lee et al. (2015) ran the model as Arctic model 29, cited
as Matrai et al. (2013).

Hill, V. J. & Zimmerman, R. C. (2010). Estimates of primary production by remote
sensing in the Arctic Ocean: assessment of accuracy with passive optical sensors.
Deep-Sea Res. I 57, 1243-1254.
Hill, V. J., Matrai, P. A., Olson, E., Suttles, S., Steele, M., Codispoti, L. A. &
Zimmerman, R. C. (2013). Synthesis of integrated primary production in the Arctic
Ocean: II. In situ and remotely sensed estimates. Prog. Oceanogr. 110, 107-125.

Units: Chl mg m-3, K(490) m-1, MLD m. Returns mg C m-2 d-1.
"""
import numpy as np

A, B = 1.04, 0.86


def pp_volumetric(chl):
    """Volumetric production from Chl, uniform with depth.

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        PP [mg C m-3 d-1].
    """
    return 10.0 ** (A + B * np.log10(np.asarray(chl, float)))


def hill13(chl, kd490, mld, depth="min", full_output=False):
    """Daily column NPP of ArcPP.

    ``IPP = 10^(1.04 + 0.86 log10 Chl) z``.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    kd490 : float
        K(490) [m-1].
    mld : float
        Mixed-layer depth [m].
    depth : {'min', 'zeu', '1.2od', 'mld'}, optional
        Integration depth: the shallower of MLD and Zeu = 4.6 / K(490) (default,
        as in the pan-Arctic estimates), Zeu, 1.2 / K(490) or the MLD.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``PP``
        [mg C m-3 d-1], ``z`` [m] and ``zeu`` [m].
    """
    zeu = 4.6 / kd490
    z = {"min": min(mld, zeu), "zeu": zeu, "1.2od": 1.2 / kd490, "mld": mld}[depth]
    pp = float(pp_volumetric(chl))
    npp = pp * z
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), PP=pp, z=float(z), zeu=float(zeu))
