"""Spectral irradiance just below the sea surface (PSM).

Spectral surface irradiance below the sea surface at a given time (PSM): clear-sky
direct and diffuse spectra, cloud and albedo corrections, Fresnel reflection, and
scaling so that the day integrates to the given daily PAR with a sine-shaped day.
"""
import numpy as np
import pandas as pd

from .. import config
from ..astronomy import daylight
from ..optics import water
from . import clear_sky as bird_irr


def instant(dtm, lat, par, wavelengths=None, cloud=0, verbose=False):
    """Subsurface spectral irradiance at a given time.

    Clear-sky direct and diffuse spectra (Bird 1984) are corrected for the
    top-of-atmosphere irradiance, cloud cover, albedo and Fresnel reflection, and
    scaled so that a sine-shaped day integrates to `par`.

    Parameters
    ----------
    dtm : datetime-like
        Date and local solar time.
    lat : float
        Latitude [degrees north].
    par : float
        Daily PAR [Einst m-2 d-1].
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.
    cloud : float, optional
        Cloud cover [%]. Default 0.
    verbose : bool, optional
        Print intermediate values.

    Returns
    -------
    dict
        ``direct``, ``diffuse`` and ``total`` spectra [Einst m-2 h-1 nm-1] just below
        the surface, and ``i_zero``, their integral [Einst m-2 h-1]. All zero when the
        sun is below the horizon.
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    scdict = water.all(wavelengths=wavelengths)

    #Calculate daylengths etc
    daydict = daylight.all(dtm, lat)
    zenithR = daydict["zenith_rad"]
    # Day length from the same declination as sunrise(), so that the sine shape below is
    # zero at sunrise and sunset (daylight.daylength uses a different declination
    # formula).
    dl = daylight.daylength_hours(dtm, lat)
    iom = par * np.pi / (2 * dl)
    if np.cos(zenithR) <= 0 or dl <= 0:
        # sun at or below the horizon
        zeros = np.zeros(len(wavelengths))
        return {"direct": zeros, "diffuse": zeros.copy(), "total": zeros.copy(),
                "i_zero": 0.0}
    if verbose:
        print('Daylength: ', daydict["daylength"])
        print('iom: ', iom)


    #Calculate bird irridiance
    components = bird_irr.all(zenith_deg=np.rad2deg(zenithR), wavelengths=wavelengths)
    direct = components['direct']
    diffuse = components['diffuse']

    # correct for seasonal variation in solar energy
    sol = daydict["TOA_Irr"]
    direct  = direct * sol / 1353.
    diffuse = diffuse * sol / 1353.
    if verbose:
        print("direct:", direct)
        print("diffuse:", diffuse)
    i_direct  =  np.sum(direct * np.cos(zenithR))
    i_diffuse =  np.sum(diffuse)
    if verbose:
        print("i_direct:", i_direct)
        print("i_diffuse:", i_diffuse)
    i_surface = i_direct + i_diffuse

    # compute and correct for albedo
    albedo = 0.28 / (1 + 6.43 * np.cos(zenithR))
    cc = cloud / 100.
    idir1 = i_direct * (1 - cc)
    flux = (((1 - 0.5 * cc) * (0.82 - albedo * (1 - cc)) * np.cos(zenithR)) /
            ((0.82 - albedo) * np.cos(zenithR)))
    idif1 = i_surface * flux - idir1
    direct = direct * (idir1 / i_direct)
    diffuse = diffuse * (idif1 / i_diffuse)

    # calculate reflection and convert watts/micron to einsteins/hr/nm
    zenithW = np.asin(np.sin(zenithR) / 1.333)
    ref = 0.5 * (np.sin(zenithR - zenithW)) ** 2 / (np.sin(zenithR + zenithW)) ** 2
    ref += 0.5 * (np.tan(zenithR - zenithW)) ** 2 / (np.tan(zenithR + zenithW)) ** 2

    # compute surface irradiance across spectrum
    wl_coeff = wavelengths * 36. / (19.87 * 6.022 * 10 ** 7)
    direct = direct * wl_coeff * np.cos(zenithR)
    diffuse = diffuse * wl_coeff

    i_surface = (direct*scdict["d_lambda"]).sum() + (diffuse*scdict["d_lambda"]).sum()
    direct = direct * (1 - ref)
    diffuse = diffuse * 0.945

    total = direct + diffuse
    reflec_loss = i_surface-(total*scdict["d_lambda"]).sum()
    if verbose:
        print('loss due to surf ref:', reflec_loss)
        print('% loss due to surf ref:',
              100*(i_surface-(total*scdict["d_lambda"]).sum())/i_surface)
        print('Total I: ', (total*scdict["d_lambda"]).sum())

    # Calculate surface irradiance from total daily surface irradiance
    # (e.g. satellite PAR)
    frac_of_day = ((pd.to_datetime(dtm) - daydict["sunrise"]).total_seconds()/3600)/dl
    i_surface_par = iom * np.sin(np.pi * np.clip(frac_of_day, 0, 1))

    if verbose:
        print('Isurface : ', i_surface.sum())
    # Adjustment to the difuse and direct component: from use of measured total daily
    # surface irradiance (
    # e.g. satellite PAR) to compute the surface irradiance at all time. SSP
    adjustment = i_surface_par / i_surface
    if verbose:
        print('adjustment: ', adjustment)
    # compute irradiance surface value
    direct = direct * adjustment
    diffuse = diffuse * adjustment
    total = direct + diffuse

    i_zero = (total*scdict["d_lambda"]).sum()
    if verbose:
        print('I_Z: ', i_zero)
    return {"direct":direct, "diffuse":diffuse, "total": total, "i_zero":i_zero}

