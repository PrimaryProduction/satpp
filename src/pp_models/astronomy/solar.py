"""
Solar geometry from latitude and yearday (no calendar dates), following the conventions of
the OSU/CAFE C code: declination 23.5 cos(2 pi (yd - 172)/365), no equation of time, and
hours counted in local solar time (noon = 12).

For datetime-based geometry with the Thekaekara top-of-atmosphere irradiance (used by the
PSM surface-light model), see `pp_models.astronomy.daylight`.
"""
import numpy as np


def declination_rad(yd):
    """Solar declination [rad] (OSU/CAFE formula)."""
    return 23.5 * np.cos(2 * np.pi * (yd - 172) / 365) * np.pi / 180


def daylength_days(lat, yd):
    """Day length as a fraction of a day."""
    x = np.clip(-np.tan(np.deg2rad(lat)) * np.tan(declination_rad(yd)), -1, 1)
    return np.arccos(x) / np.pi


def daylength_hours(lat, yd):
    """Day length [h]."""
    return float(daylength_days(lat, yd) * 24.0)


def sun_times(lat, yd):
    """Sunrise and sunset in local solar hours."""
    half = daylength_hours(lat, yd) / 2
    return 12.0 - half, 12.0 + half


def noon_zenith_deg(lat, yd):
    """Solar zenith angle at noon [deg] (the C code's cos(pi) construction reduces to this)."""
    return abs(lat - np.rad2deg(declination_rad(yd)))


def solar_zenith_deg(lat, yd, hour):
    """Solar zenith angle [deg] at local solar `hour`."""
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    h = np.deg2rad(15.0 * (np.asarray(hour, float) - 12.0))
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return np.rad2deg(np.arccos(np.clip(cosz, -1, 1)))


def solar_cosine(lat, yd, frac):
    """cos(solar zenith) at fractions `frac` (0..1) of the photoperiod, sunrise to sunset."""
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    h0 = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))
    h = -h0 + 2 * h0 * np.asarray(frac, float)
    return np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h), 0, 1)


def mean_daylight_zenith_deg(lat, yd, n=200):
    """Mean solar zenith angle over daylight hours [deg]."""
    decl = declination_rad(yd)
    phi = np.deg2rad(lat)
    x = np.clip(-np.tan(phi) * np.tan(decl), -1, 1)
    h0 = np.arccos(x)                                  # half-day hour angle
    if h0 <= 0:
        return 90.0
    h = np.linspace(-h0, h0, n)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return float(np.rad2deg(np.arccos(np.clip(cosz, -1, 1))).mean())
