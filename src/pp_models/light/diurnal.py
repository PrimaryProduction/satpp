"""Distribution of daily PAR over the day."""
import numpy as np

from ..astronomy.solar import solar_zenith_deg, sun_times


def diurnal_par(PAR_day, lat, yd, hours):
    """Instantaneous PAR [mol photons m-2 h-1] at local solar `hours` for a clear-sky-shaped day.

    The shape is cos(zenith) between sunrise and sunset, scaled so that it integrates to
    PAR_day [mol photons m-2 d-1].
    """
    rise, sets = sun_times(lat, yd)
    tt = np.linspace(rise, sets, 721)
    shape = np.cos(np.deg2rad(solar_zenith_deg(lat, yd, tt)))
    norm = np.trapezoid(np.clip(shape, 0, None), tt)
    h = np.asarray(hours, float)
    s = np.where((h > rise) & (h < sets), np.cos(np.deg2rad(solar_zenith_deg(lat, yd, h))), 0.0)
    return PAR_day * np.clip(s, 0, None) / norm


def sine_day(PAR_day, daylength_h, t_since_sunrise):
    """PAR [mol photons m-2 h-1] for a sine-shaped day: PAR pi/(2 DL) sin(pi t / DL)."""
    return PAR_day * np.pi / (2 * daylength_h) * np.sin(np.pi * np.asarray(t_since_sunrise, float) / daylength_h)
