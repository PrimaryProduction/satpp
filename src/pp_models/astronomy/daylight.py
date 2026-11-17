"""Datetime-based solar geometry used by the PSM.

Declination follows Spencer (1971), the top-of-atmosphere irradiance follows
Thekaekara (1973), and ``daylength`` uses the Brock model (Forsythe et al. 1995).
Times are local solar time taken from the datetime.
"""

import numpy as np
import pandas as pd


def all(dtm, lat):
    """Top-of-atmosphere irradiance, sunrise, day length and zenith angle.

    Parameters
    ----------
    dtm : datetime-like
        Date and local solar time.
    lat : float
        Latitude [degrees north].

    Returns
    -------
    dict
        ``TOA_Irr`` [W m-2], ``sunrise`` (Timestamp), ``daylength`` [h, Brock model]
        and ``zenith_rad`` [rad] at `dtm`.
    """
    dtm = pd.to_datetime(dtm)
    sunr = sunrise(dtm, lat)
    return dict(
        TOA_Irr = thekaekara(dtm),
        sunrise = sunr,
        daylength = daylength(dtm, lat),
        zenith_rad = zenith(dtm, lat)
    )

def time_of_day(dtm):
    """Decimal hour of a datetime.

    Parameters
    ----------
    dtm : datetime-like
        Date and time.

    Returns
    -------
    float
        Hour of the day [h].
    """
    dtm = pd.to_datetime(dtm)
    #return dtm.hour/24 + dtm.minute/60/24 + dtm.second/60/60/24
    return dtm.hour + dtm.minute/60 + dtm.second/60/60

def thekaekara(dtm):
    """Top-of-atmosphere solar irradiance for the day of the year.

    Linear interpolation in the Thekaekara (1973) table.

    Parameters
    ----------
    dtm : datetime-like
        Date.

    Returns
    -------
    float
        Solar irradiance [W m-2].
    """
    dtm = pd.to_datetime(dtm)
    jday = dtm.day_of_year
    day_points = [
        0., 3., 31., 42., 59., 78., 90., 93., 120., 133., 151., 170.,
        181., 183., 206., 212., 243., 265., 273., 277., 304., 306.,
        334., 355., 365.
    ]
    ir_points = [
        1399., 1399., 1393., 1389., 1378., 1364., 1355., 1353.,
        1332., 1324., 1316., 1310., 1309., 1309., 1312., 1313.,
        1329., 1344., 1350., 1353., 1347., 1375., 1392., 1398., 1399.
    ]

    # Linear interpolation in the table. (The loop used to compare the index i with jday
    # instead of day_points[i], so from late January on it extrapolated the last
    # segment;
    # the error cancels when the spectrum is scaled to daily PAR.)
    return float(np.interp(jday, day_points, ir_points))

def delta(dtm):
    """Solar declination (Spencer 1971).

    Parameters
    ----------
    dtm : datetime-like
        Date.

    Returns
    -------
    float
        Declination [rad].
    """
    dtm = pd.to_datetime(dtm)
    day_of_year = dtm.day_of_year
    theta = (2 * np.pi * day_of_year) / 365.
    delta = (0.006918 -
             0.399912 * np.cos(theta) +
             0.070257 * np.sin(theta) -
             0.006758 * np.cos(2. * theta) +
             0.000907 * np.sin(2. * theta) -
             0.002697 * np.cos(3. * theta) +
             0.001480 * np.sin(3. * theta))
    return delta



def zenith(dtm, lat):
    """Solar zenith angle at a given date and local solar time.

    Parameters
    ----------
    dtm : datetime-like
        Date and local solar time.
    lat : float
        Latitude [degrees north].

    Returns
    -------
    float
        Zenith angle [rad].
    """
    dtm = pd.to_datetime(dtm)
    tod = time_of_day(dtm)
    dlt = delta(dtm)
    phi = np.deg2rad(lat)
    th  = (tod - 12) * (np.pi / 12)
    zen = np.sin(dlt) * np.sin(phi) + np.cos(dlt) * np.cos(phi) * np.cos(th)
    zen = np.maximum(zen, -1)
    zen = np.minimum(zen,  1)
    return (np.pi / 2.) - np.asin(zen)

def zenith_time(dtm, lat, zenith_deg, return_dtm=True):
    """Morning time at which the sun reaches a given zenith angle.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    zenith_deg : float or ndarray
        Zenith angle [degrees].
    return_dtm : bool, optional
        Return a Timestamp (default) instead of a decimal hour.

    Returns
    -------
    Timestamp, float, ndarray or None
        Time before noon at which the zenith angle is `zenith_deg`. For a scalar
        angle the sun never reaches, None (or -1.0 if `return_dtm` is False). For an
        array, decimal hours with -1 where the angle is never reached and 0 where the
        sun never sets.
    """
    dtm = pd.to_datetime(dtm)
    dlt = delta(dtm)
    phi = np.deg2rad(lat)
    zenith_rad  = np.deg2rad(zenith_deg)
    cos_theta   = ((np.cos(zenith_rad) - (np.sin(dlt) * np.sin(phi))) /
                   (np.cos(dlt) * np.cos(phi)))
    theta_1     = np.arccos(cos_theta)

    def scalar_theta2time(theta_1):
        """Convert one hour angle to a time.

        Parameters
        ----------
        theta_1 : float
            Hour angle [rad].

        Returns
        -------
        Timestamp, float or None
            Time of day, as described in `zenith_time`.
        """
        if cos_theta <= -1.0:
            local_time = 0.0
        elif cos_theta >= 1.0:
            # The sun never gets this close to the zenith on this day
            return None if return_dtm else -1.0
        else:
            local_time = 12.0 + (theta_1 / (np.pi / 12.0))
        if local_time > 12.0 :
            local_time = 24.0 - local_time
        if return_dtm:
            return decimal_hour_to_dtm(dtm, local_time)
        return local_time

    def array_theta2time(theta_1):
        """Convert an array of hour angles to decimal hours.

        Parameters
        ----------
        theta_1 : ndarray
            Hour angles [rad].

        Returns
        -------
        ndarray
            Decimal hours, as described in `zenith_time`.
        """
        local_time = 12.0 + (theta_1 / (np.pi / 12.0))
        local_time[cos_theta <= -1.0] =  0
        local_time[cos_theta >= 1.0]  = -1
        local_time[local_time > 12.0] = 24.0 - local_time[local_time > 12.0]
        return local_time

    try:
        return array_theta2time(theta_1)
    except TypeError:
        return scalar_theta2time(theta_1)

def decimal_hour_to_dtm(dtm, hour):
        """Combine a date and a decimal hour into a Timestamp.

        Parameters
        ----------
        dtm : Timestamp
            Date.
        hour : float
            Decimal hour [h].

        Returns
        -------
        Timestamp
            Date at the given hour, to the second.
        """
        mn,hr = np.modf(hour)
        sc,mn = np.modf(mn*60)
        _, sc = np.modf(sc*60)
        return dtm.normalize() + pd.Timedelta(f'{hr:02.0f}:{mn:02.0f}:{sc:02.0f}')


def sunrise(dtm, lat, return_dtm=True, return_all=False):
    """Time of sunrise.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    return_dtm : bool, optional
        Return a Timestamp (default) instead of a decimal hour.
    return_all : bool, optional
        Also return the declination and the latitude in radians.

    Returns
    -------
    sunrise : Timestamp or float
        Time of sunrise.
    delta : float
        Declination [rad], only if `return_all` is True.
    phi : float
        Latitude [rad], only if `return_all` is True.
    """
    dtm = pd.to_datetime(dtm)
    phi = np.deg2rad(lat)
    phidel = -np.tan(phi) * np.tan(delta(dtm))
    phidel = np.maximum(phidel, -1)
    phidel = np.minimum(phidel,  1)
    srise = 12 - np.rad2deg(np.arccos(phidel)) / 15
    if return_dtm:
        srise = decimal_hour_to_dtm(dtm, srise)
    if return_all:
        return srise, delta(dtm), phi
    else:
        return srise

def time_range(dtm, lat, steps=12, zenith_deg=None):
    """Equally spaced times between sunrise and the symmetric afternoon time.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    steps : int, optional
        Number of times. Default 12.
    zenith_deg : float, optional
        Start when the sun reaches this zenith angle instead of at sunrise.

    Returns
    -------
    DatetimeIndex
        Times from the start to its mirror image about noon.
    """
    dtm = pd.to_datetime(dtm)
    dtm1 = None if zenith_deg is None else zenith_time(dtm, lat, zenith_deg)
    if dtm1 is None:
        # no zenith limit, or the sun never reaches zenith_deg: start at sunrise
        dtm1 = sunrise(dtm, lat)
    noon = dtm.normalize() + pd.Timedelta('12:00:00')
    return pd.date_range(dtm1, noon+(noon-dtm1), periods=steps)



def daylength_hours(dtm, lat):
    """Day length consistent with `sunrise`.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].

    Returns
    -------
    float
        Day length [h], ``2 (12 - sunrise)``.
    """
    return 2 * (12 - sunrise(dtm, lat, return_dtm=False))


def time_midpoints(dtm, lat, steps=12):
    """Mid-points of equal intervals between sunrise and sunset.

    Integrating a rate over these times with the midpoint rule gives a daily total,
    and `pp_models.light.surface.instant` never sees sunrise or sunset exactly.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    steps : int, optional
        Number of intervals. Default 12.

    Returns
    -------
    times : DatetimeIndex
        Interval mid-points.
    dt_h : float
        Interval length [h].
    """
    dtm = pd.to_datetime(dtm)
    sr = sunrise(dtm, lat)
    dl = daylength_hours(dtm, lat)
    frac = (np.arange(steps) + 0.5) / steps
    return pd.DatetimeIndex([sr + pd.Timedelta(hours=f * dl) for f in frac]), dl / steps


def daylength(dtm, lat):
    """Day length with the Brock model.

    Parameters
    ----------
    dtm : datetime-like
        Date.
    lat : float or array_like
        Latitude [degrees north].

    Returns
    -------
    float or ndarray
        Day length [h]; 24 under the midnight sun and 0 in polar night.

    References
    ----------
    Forsythe, W. C. et al. (1995). A model comparison for daylength as a function of
    latitude and day of year. Ecological Modelling, 80, 87-95.
    """
    dtm = pd.to_datetime(dtm)
    day_of_year = dtm.day_of_year
    latInRad = np.deg2rad(lat)
    declinationOfEarth = 23.45*np.sin(np.deg2rad(360.0*(283.0+day_of_year)/365.0))
    mask = -np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))
    hourAngle = np.rad2deg(
        np.arccos(-np.tan(latInRad) * np.tan(np.deg2rad(declinationOfEarth))))
    day_hours = np.atleast_1d(2.0*hourAngle/15.0)
    day_hours[mask<=-1.0] = 24.0
    day_hours[mask>= 1.0] = 0
    day_hours = np.squeeze(day_hours)
    return day_hours.item() if day_hours.ndim==0 else day_hours
    #return 2 * (12. - sunrise(dtm, lat, return_dtm=False))


#def mns_to_doy(mnlist):
#    """_summary_
#
#    Parameters
#    ----------
#    mnlist
#        list of months to convert
#
#    Returns
#    -------
#        _description_
#    """
#    mnlen = [31,28,31,30,31,30,31,31,30,31,30,31]
#    np.cumsum(mnlen) - 15
#    cmnlen = np.cumsum(mnlen) - 15
#    return cmnlen[mnlist-1]
