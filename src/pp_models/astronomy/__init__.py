"""Solar geometry and day length.

solar     : yearday-based geometry (OSU/CAFE conventions), used by most models
daylight  : datetime-based geometry and top-of-atmosphere irradiance (PSM)
"""
from . import daylight, solar  # noqa: F401
