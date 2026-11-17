"""Zoffoli et al. (2018) absorption-based primary production model.

Zoffoli, Lee & Marra (2018, Front. Mar. Sci. 5:446) regional and dynamic quantum yield
for the absorption-based model (AbPM). PP = integral phi(z) a_ph(l) PAR_day(z,l) dl dz
with the Kiefer & Mitchell (1983) yield and no photoinhibition term:

    phi(z) = phi_m K_phi / (K_phi + PAR_day(z))                                  (Eq. 3)

Parameter sets (Table / Eqs. 8-11):
    "hot"          phi_m = 0.0395 (constant), K_phi = 0.215 PAR_day(0+) - 0.614  (Eq. 9)
    "bats"         phi_m = -0.1071 SST/20 + 0.1828 (<= 0.125)              (Eq. 10)
                   K_phi = 0.51 PAR_day(0+) - 4.14                         (Eq. 11)
    "hot_static"   phi_m = 0.0395, K_phi = 9.5   (median modelled values)
    "bats_static"  phi_m = 0.060,  K_phi = 15.7
PAR_day(0+) is daily PAR above the surface. Eq. 8 (phi_m from SST at HOT) is printed but
was not used by the authors (R2 = 0.17), so it is not offered.

The light, absorption and Kd treatment is that of pp_models.models.abpm (Lee et al. 1998
aph shape from aph(443), Lee et al. 2005 Kd, daily integration to the 1 % light depth)
with nu = 0. The paper integrated to fixed depths (125 m at HOT, 120 m at BATS);
`zeu_frac` controls the cut-off here. The fits come from two subtropical stations and do
not transfer elsewhere without refitting.
"""
from . import abpm

SETS = ("hot", "bats", "hot_static", "bats_static")


def parameters(region, PAR, sst):
    """Quantum-yield parameters of Zoffoli et al. (2018).

    Parameters
    ----------
    region : {'hot', 'bats', 'hot_static', 'bats_static'}
        Parameter set.
    PAR : float
        Daily PAR [mol photons m-2 d-1] (dynamic sets).
    sst : float
        Temperature [degrees C] (BATS set).

    Returns
    -------
    phi_m : float
        Maximum quantum yield [mol C (mol photons)-1].
    K_phi : float
        Half-saturation PAR [mol photons m-2 d-1], at least 1e-3.
    """
    if region == "hot":
        return 0.0395, max(0.215 * PAR - 0.614, 1e-3)
    if region == "bats":
        return min(-0.1071 * sst / 20 + 0.1828, 0.125), max(0.51 * PAR - 4.14, 1e-3)
    if region == "hot_static":
        return 0.0395, 9.5
    if region == "bats_static":
        return 0.060, 15.7
    raise ValueError(region)


def zoffoli18(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst, region="bats",
              zeu_frac=0.01, full_output=False):
    """Daily NPP of the AbPM with the regional yields of Zoffoli et al. (2018).

    The AbPM optics and light with nu = 0 and the yield parameters from
    `parameters`.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    adg_443 : float
        CDOM + detritus absorption at 443 nm [m-1].
    bbp_443 : float
        Particulate backscattering at 443 nm [m-1].
    bbp_s : float
        Spectral slope of particulate backscattering.
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Sea surface temperature [degrees C].
    region : {'hot', 'bats', 'hot_static', 'bats_static'}, optional
        Parameter set. Default 'bats'.
    zeu_frac : float, optional
        Light level that defines the euphotic depth. Default 0.01.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        the AbPM fields, ``phi_m``, ``K_phi``, ``region`` and ``pp_z``.
    """
    phi_m, k_phi = parameters(region, PAR, sst)
    out = abpm.abpm(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst=sst,
                    phi_m=phi_m,
                    K_phi=k_phi, nu=0.0, zeu_frac=zeu_frac, full_output=full_output)
    if not full_output:
        return out
    out.update(phi_m=phi_m, K_phi=k_phi, region=region, pp_z=out.get("npp_z"))
    return out
