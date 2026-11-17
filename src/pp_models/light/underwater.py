
"""
Propagation of light below the sea surface.

compute_profile   spectral Ed(z) through a Chl profile with the PSM bio-optics (absorption by
                  size class, CDOM tied to aph(440), Chl-dependent backscatter), direct and
                  diffuse light treated through the mean cosine
propagate         Ed(z, l) from a surface spectrum and Kd(z, l), layer by layer
refracted_mu      cosine of the in-water solar zenith angle (Snell)
"""
import numpy as np

from .. import config
from ..optics import water
from ..optics.phytoplankton import calc_ac


def refracted_mu(cosz, n=1.341):
    """Cosine of the refracted (in-water) solar zenith angle."""
    sinz = np.sqrt(np.clip(1 - np.asarray(cosz, float) ** 2, 0, 1))
    return np.sqrt(1 - (sinz / n) ** 2)


def propagate(Ed0, kd, dz):
    """Ed(z, l) from a surface spectrum Ed0(l) and Kd(z, l) on a regular grid of step dz,
    integrating Kd with the trapezoid rule (Ed(0) = Ed0)."""
    tau = np.concatenate([np.zeros((1, kd.shape[1])), np.cumsum(0.5 * (kd[1:] + kd[:-1]) * dz, axis=0)])
    return Ed0 * np.exp(-tau)


def compute_profile(chl_profile,
                    zenith_deg,
                    direct,
                    diffuse,
                    yellow_substance=0.3,
                    wavelengths=None,
                    depths=None):
    depths = config.depths if depths is None else depths
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    yellow_substance = config.yellow_substance if yellow_substance is None else yellow_substance
    scdict = water.all(wavelengths=wavelengths)

    zenw = np.arcsin(np.sin(np.deg2rad(zenith_deg)) / 1.333)

    I0 = direct + diffuse
    mu_d = (direct * np.cos(zenw) + diffuse * 0.831000) / I0
    
    ac,_ = calc_ac(chl_profile, wavelengths)
    ac440idx = np.argmin(np.abs(wavelengths-440))
    ac440 = ac[:,ac440idx]
    ay440 = yellow_substance * ac440
    atot = scdict["aw"] + ac + (ay440[:,np.newaxis] * scdict["ay"]) + 2.0 * scdict["bbr"]


    power = -np.log10(chl_profile)
    bc660 = 0.407 * chl_profile**0.795
    bbtilda = (0.78 + 0.42 * power) * 0.01
    bbtilda[bbtilda < 0.0005] = 0.0005
    bbtilda[bbtilda > 0.01] = 0.01
    
    bc = bc660[:,np.newaxis] * (660.0 / wavelengths)**power[:,np.newaxis]
    bc[bc < 0]=0.0
    bb = bc * bbtilda[:,np.newaxis] + scdict["bw"] * 0.50
    K = (atot + bb) / mu_d
    
    # Irradiance at the top of each layer: Iz[0] is the subsurface value I0, and
    # Iz[j] = I0 * prod_{i<j} exp(-K_i dz_i). (Previously Izlist[1:] was used, which
    # attenuated the surface value by one layer and shifted the profile down one step.)
    Izlist = [I0,]
    for dz, Ki in zip(np.gradient(depths), K):
        Izlist.append(Izlist[-1] * np.exp(-Ki * dz))
    Iz = np.array(Izlist)[:-1,:]
    izpar=(Iz*scdict["d_lambda"]).sum(axis=1)
    euphotic_depth = depths[np.nonzero(izpar/izpar[0]>=0.01)[0].max()]
    return dict(Iz=Iz, IzPAR=izpar, K=K, mu_d=mu_d,
                euphotic_depth=euphotic_depth, atot=atot)
