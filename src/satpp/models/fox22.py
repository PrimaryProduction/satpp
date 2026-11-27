"""Photoacclimation growth of Fox et al. (2020) with the carbon of Fox et al. (2022).

Fox et al. (2020) estimated phytoplankton carbon and division rate along the NAAMES
cruises with the photoacclimation model (PaM) of Behrenfeld et al. (2016). The
carbon to Chl ratio θ = C_phyto : Chl has a deep-mixing baseline and a
shallow-mixing correction (their Eqs. 3-6, with the signs of the 2021 corrigendum):

    θ_DM  = 19 exp(0.038 PAR^0.45 / K_d)
    Δθ_SM = [1 + exp(-0.15 PAR)] / [1 + exp(-3 I_g)],   I_g = PAR exp(-0.5 K_d MLD)
    θ_PaM = θ_DM Δθ_SM
    K_d   = 0.0166 + 0.0773 Chl^0.6715                        (Morel et al. 2007)

with PAR in mol photons m-2 h-1. Δθ_SM = 1 for mixed layers deeper than six optical
depths. Division rate follows from the two θ through published μ-θ relationships
(their Fig. 2), times a light term that falls with depth (Eq. 7, as corrected):

    μ(z) = (-16.80 / θ_DM + 1.57) (47.03 / θ_PaM + 0.0125) [1 - exp(-5 PAR(z))]

The first factor is the light-limited relationship (Laws & Bannister 1980), the second
the nutrient-limited one (Halsey et al. 2014). NPP(z) = μ(z) C_phyto, with C_phyto
uniform through the photic layer, and the column is integrated through the euphotic
zone (1 % light, 4.6 / K_d).

The Supporting Information of Fox et al. (2022) gives two changes to the 2020
calculation, both used by ``fox22``. Below the mixed layer θ_DM replaces θ_PaM in the
nutrient factor, because the shallow-mixing correction applies to the mixed layer
only. And NPP is integrated to the 0.1 % light depth (6.9 / K_d). For iron-limited
waters (EXPORTS, northeast Pacific) the nutrient factor becomes
30.01 / θ_PaM + 0.01, from cultures of Price (2005) (``iron=True``).

Fox et al. (2022) kept this growth rate and changed the carbon. From the particulate
backscattering at 470 nm and the ratio of non-water absorption at 690 and 580 nm, a
coarse index of community composition (their Eqs. 3-5):

    C_var = (b_bp(470) - 0.00027) 12287 a_nw(690) / a_nw(580)    mg C m-3
    C_bbp = 12128 b_bp(470) + 0.59                    (Graff et al. 2015, fixed)
    C_mod = θ_PaM Chl                                 (Fox et al. 2020)

The absorption ratio needs hyperspectral absorption (in situ, or PACE OCI). It ranged
from about 0.4 to 2 in their data (their Fig. 2): low for cyanobacteria and
haptophytes, high for diatoms and dinoflagellates.

Choices this module makes where the papers do not give the detail:
  * PAR [mol photons m-2 h-1] is the daylight mean, daily PAR / day length. The papers
    used underway PAR at 1 min resolution, averaged by station.
  * PAR(z) = PAR exp(-K_d z) in the light term of μ, with the same hourly units.
  * The six-optical-depth rule: Δθ_SM = 1 when K_d MLD > 6.
  * Fox et al. (2022) used the iron-limited form only where Fast Repetition Rate
    fluorometry showed iron stress; here it is a switch.

Fox, J., Behrenfeld, M. J., Haëntjens, N., Chase, A., Kramer, S. J., Boss, E.,
Karp-Boss, L., Fisher, N. L., Penta, W. B., Westberry, T. K. & Halsey, K. H. (2020).
Phytoplankton growth and productivity in the western North Atlantic: observations of
regional variability from the NAAMES field campaigns. Front. Mar. Sci. 7, 24.
Corrigendum (2021), Front. Mar. Sci. 8, 658982.
Fox, J., Kramer, S. J., Graff, J. R., Behrenfeld, M. J., Boss, E., Tilstone, G. &
Halsey, K. H. (2022). An absorption-based approach to improved estimates of
phytoplankton biomass and net primary production. Limnol. Oceanogr. Lett. 7, 419-426,
and its Supporting Information.

Units: PAR mol photons m-2 d-1, Chl mg m-3, b_bp m-1, MLD m. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours

BBP_BACKGROUND, SCALE_VAR = 0.00027, 12287.0
NUTRIENT = {False: (47.03, 0.0125), True: (30.01, 0.01)}   # (a, b) in a / θ + b
SCALE_BBP, OFFSET_BBP = 12128.0, 0.59


def kd_par(chl):
    """K_d for PAR from Chl (Morel et al. 2007), Eq. (4).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].

    Returns
    -------
    ndarray
        K_d [m-1].
    """
    return 0.0166 + 0.0773 * np.asarray(chl, float) ** 0.6715


def theta(par_h, kd, mld):
    """Carbon to Chl ratios of the photoacclimation model, Eqs. (3)-(6).

    Parameters
    ----------
    par_h : float
        PAR [mol photons m-2 h-1].
    kd : float
        K_d [m-1].
    mld : float
        Mixed-layer depth [m].

    Returns
    -------
    theta_dm, theta_pam : float
        Deep-mixing and full C:Chl [g g-1].
    """
    t_dm = 19.0 * np.exp(0.038 * par_h**0.45 / kd)
    if kd * mld > 6.0:
        return t_dm, t_dm
    ig = par_h * np.exp(-0.5 * kd * mld)
    d_sm = (1 + np.exp(-0.15 * par_h)) / (1 + np.exp(-3.0 * ig))
    return t_dm, t_dm * d_sm


def growth(theta_dm, theta_pam, par_z, iron=False):
    """Division rate, Eq. (7) of the 2021 corrigendum.

    Parameters
    ----------
    theta_dm : float
        Deep-mixing C:Chl [g g-1].
    theta_pam : float or array_like
        C:Chl in the nutrient factor [g g-1], per depth if an array.
    par_z : array_like
        PAR at depth [mol photons m-2 h-1].
    iron : bool, optional
        Use the iron-limited nutrient factor (Fox et al. 2022, SI Eq. 7).

    Returns
    -------
    ndarray
        μ [d-1], zero where the light-limited factor is negative (θ_DM < 10.7).
    """
    mu_light = max(-16.80 / theta_dm + 1.57, 0.0)
    a, b = NUTRIENT[iron]
    mu_nut = a / np.asarray(theta_pam, float) + b
    return mu_light * mu_nut * (1 - np.exp(-5.0 * np.asarray(par_z, float)))


def carbon(chl=None, bbp470=None, ratio=None, theta_pam=None, method="var"):
    """Phytoplankton carbon, Eqs. (3)-(5) of Fox et al. (2022).

    Parameters
    ----------
    chl : float, optional
        Chl [mg m-3] (for ``method='mod'``).
    bbp470 : float, optional
        b_bp(470) [m-1] (for 'var' and 'bbp').
    ratio : float, optional
        a_nw(690) / a_nw(580) (for 'var').
    theta_pam : float, optional
        C:Chl [g g-1] (for 'mod').
    method : {'var', 'bbp', 'mod'}, optional
        Absorption-scaled backscatter (Fox et al. 2022, default), fixed scaling
        (Graff et al. 2015) or the photoacclimation model (Fox et al. 2020).

    Returns
    -------
    float
        C_phyto [mg C m-3], not below zero.
    """
    if method == "var":
        c = (bbp470 - BBP_BACKGROUND) * ratio * SCALE_VAR
    elif method == "bbp":
        c = SCALE_BBP * bbp470 + OFFSET_BBP
    elif method == "mod":
        c = theta_pam * chl
    else:
        raise ValueError(method)
    return max(float(c), 0.0)


def fox22(PAR, chl, mld, lat, yd, bbp470=None, ratio=1.0, method="var",
          version=2022, iron=False, dz=0.5, full_output=False):
    """Daily column NPP.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m].
    lat : float
        Latitude [degrees].
    yd : float
        Day of year.
    bbp470 : float, optional
        b_bp(470) [m-1]; required for ``method`` 'var' and 'bbp'.
    ratio : float, optional
        a_nw(690) / a_nw(580). Default 1.
    method : {'var', 'bbp', 'mod'}, optional
        Carbon estimate; see :func:`carbon`. 'mod' is the Fox et al. (2020) carbon.
    version : {2022, 2020}, optional
        2022 (default): θ_DM below the MLD and integration to 0.1 % light. 2020: θ_PaM
        throughout and integration to 1 % light.
    iron : bool, optional
        Iron-limited nutrient factor. Default False.
    dz : float, optional
        Depth step [m].
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``mu`` [d-1], ``pp_z`` [mg C m-3 d-1], ``C`` [mg C m-3], ``theta_dm``,
        ``theta_pam``, ``kd`` and ``zeu`` (the integration depth).
    """
    DL = float(daylength_hours(lat, yd))
    if not (PAR > 0 and chl > 0 and DL > 0):
        return dict(NPP=0.0) if full_output else 0.0
    par_h = PAR / DL
    kd = float(kd_par(chl))
    t_dm, t_pam = theta(par_h, kd, mld)
    c = carbon(chl, bbp470, ratio, t_pam, method)
    zeu = (6.9 if version == 2022 else 4.6) / kd
    z = np.append(np.arange(0.0, zeu, dz), zeu)
    t_nut = np.where(z > mld, t_dm, t_pam) if version == 2022 else t_pam
    mu = growth(t_dm, t_nut, par_h * np.exp(-kd * z), iron)
    pp_z = mu * c
    npp = float(np.trapezoid(pp_z, z))
    if full_output:
        return dict(NPP=npp, z=z, mu=mu, pp_z=pp_z, C=c, theta_dm=float(t_dm),
                    theta_pam=float(t_pam), kd=kd, zeu=zeu)
    return npp


def fox20(PAR, chl, mld, lat, yd, dz=0.5, full_output=False):
    """Daily column NPP with the photoacclimation carbon of Fox et al. (2020).

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m].
    lat : float
        Latitude [degrees].
    yd : float
        Day of year.
    dz : float, optional
        Depth step [m].
    full_output : bool, optional
        Return a dict of intermediate fields, as for :func:`fox22`.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1].
    """
    return fox22(PAR, chl, mld, lat, yd, method="mod", version=2020, dz=dz,
                 full_output=full_output)
