"""Solar geometry and day length.

Modules
-------
solar
    Yearday-based geometry with the OSU/CAFE conventions, used by most models.
daylight
    Datetime-based geometry and top-of-atmosphere irradiance, used by the PSM.
"""
from . import daylight, solar  # noqa: F401
