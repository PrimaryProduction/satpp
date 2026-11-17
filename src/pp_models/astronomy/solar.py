"""Solar geometry from latitude and yearday.

The functions follow the conventions of the OSU/CAFE C code: the declination is
``23.5 cos(2 pi (yd - 172) / 365)`` degrees, there is no equation of time, and
hours are local solar time (noon = 12). For datetime-based geometry with the
Thekaekara top-of-atmosphere irradiance, used by the PSM surface-light model, see
`pp_models.astronomy.daylight`.
"""
import numpy as np


def declination_rad(yd):
    """Solar declination with the OSU/CAFE formula.

    Parameters
    ----------
    yd : float or array_like
        Day of the year.

    Returns
    -------
    float or ndarray
        Declination [rad].
    """
    return 23.5 * np.cos(2 * np.pi * (yd - 172) / 365) * np.pi / 180


def daylength_days(lat, yd):
    """Day length as a fraction of a day.

    Parameters
    ----------
    lat : float or array_like
        Latitude [degrees north].
    yd : float or array_like
        Day of the year.

    Returns
    -------
    float or ndarray
        Day length [d], between 0 (polar night) and 1 (midnight sun).
    """
    x = np.clip(-np.tan(np.deg2rad(lat)) * np.tan(declination_rad(yd)), -1, 1)
    return np.arccos(x) / np.pi


def daylength_hours(lat, yd):
    """Day length in hours.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.

    Returns
    -------
    float
        Day length [h].
    """
    return float(daylength_days(lat, yd) * 24.0)


def sun_times(lat, yd):
    """Sunrise and sunset in local solar time.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.

    Returns
    -------
    sunrise, sunset : float
        Times [h], symmetric about noon.
    """
    half = daylength_hours(lat, yd) / 2
    return 12.0 - half, 12.0 + half


def noon_zenith_deg(lat, yd):
    """Solar zenith angle at local noon.

    The C code's construction with ``cos(pi)`` reduces to ``|lat - declination|``.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.

    Returns
    -------
    float
        Zenith angle [degrees].
    """
    return abs(lat - np.rad2deg(declination_rad(yd)))


def solar_zenith_deg(lat, yd, hour):
    """Solar zenith angle at a given local solar time.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    hour : float or array_like
        Local solar time [h].

    Returns
    -------
    float or ndarray
        Zenith angle [degrees]; values above 90 mean the sun is below the horizon.
    """
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    h = np.deg2rad(15.0 * (np.asarray(hour, float) - 12.0))
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return np.rad2deg(np.arccos(np.clip(cosz, -1, 1)))


def solar_cosine(lat, yd, frac):
    """Cosine of the solar zenith angle at fractions of the photoperiod.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    frac : float or array_like
        Fraction of the photoperiod, 0 at sunrise and 1 at sunset.

    Returns
    -------
    float or ndarray
        Cosine of the zenith angle, clipped to [0, 1].
    """
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    h0 = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))
    h = -h0 + 2 * h0 * np.asarray(frac, float)
    return np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h),
                   0, 1)


def mean_daylight_zenith_deg(lat, yd, n=200):
    """Mean solar zenith angle over the daylight hours.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    n : int, optional
        Number of hour angles between sunrise and sunset. Default 200.

    Returns
    -------
    float
        Mean zenith angle [degrees]; 90 during polar night.
    """
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    x = np.clip(-np.tan(phi) * np.tan(decl), -1, 1)
    h0 = np.arccos(x)                                  # half-day hour angle
    if h0 <= 0:
        return 90.0
    h = np.linspace(-h0, h0, n)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return float(np.rad2deg(np.arccos(np.clip(cosz, -1, 1))).mean())
