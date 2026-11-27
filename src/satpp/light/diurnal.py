"""Distribution of daily PAR over the day."""
import numpy as np

from ..astronomy.solar import solar_zenith_deg, sun_times


def diurnal_par(PAR_day, lat, yd, hours):
    """Instantaneous PAR for a clear-sky-shaped day.

    The shape is cos(zenith) between sunrise and sunset, scaled so that the day
    integrates to `PAR_day`.

    Parameters
    ----------
    PAR_day : float
        Daily PAR [mol photons m-2 d-1].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    hours : float or array_like
        Local solar times [h].

    Returns
    -------
    ndarray
        PAR [mol photons m-2 h-1] at `hours`, zero outside daylight.
    """
    rise, sets = sun_times(lat, yd)
    tt = np.linspace(rise, sets, 721)
    shape = np.cos(np.deg2rad(solar_zenith_deg(lat, yd, tt)))
    norm = np.trapezoid(np.clip(shape, 0, None), tt)
    h = np.asarray(hours, float)
    s = np.where((h > rise) & (h < sets),
                 np.cos(np.deg2rad(solar_zenith_deg(lat, yd, h))), 0.0)
    return PAR_day * np.clip(s, 0, None) / norm


def sine_day(PAR_day, daylength_h, t_since_sunrise):
    """PAR over a sine-shaped day.

    ``PAR(t) = PAR_day pi / (2 DL) sin(pi t / DL)``.

    Parameters
    ----------
    PAR_day : float
        Daily PAR [mol photons m-2 d-1].
    daylength_h : float
        Day length DL [h].
    t_since_sunrise : float or array_like
        Time since sunrise [h].

    Returns
    -------
    float or ndarray
        PAR [mol photons m-2 h-1].
    """
    t = np.asarray(t_since_sunrise, float)
    return PAR_day * np.pi / (2 * daylength_h) * np.sin(np.pi * t / daylength_h)
