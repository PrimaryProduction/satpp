"""Colormaps and colour limits shared by the figures.

Every colour-mapped field of one kind (absorption, irradiance, attenuation,
production, ratios, correlations) uses the same `ColourScale`, so that a colour
means the same on every page. The limits set here are the defaults; a figure that
needs other limits, e.g. because its field is in other units, passes ``vmin`` and
``vmax`` to the methods::

    from satpp.figure_settings import ABSORPTION
    ax.pcolormesh(wl, z, aph, **ABSORPTION.kwargs())
    ABSORPTION.contourf(ax, wl, z, aph)
    ax.pcolormesh(wl, z, E, **IRRADIANCE.kwargs(vmin=1e-3, vmax=10))
    IRRADIANCE.colorbar(IRRADIANCE.contourf(ax, wl, z, E, **decade_limits(E)))

To change a default for every figure, change it here.
"""
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator


@dataclass(frozen=True)
class ColourScale:
    """Colormap, colour limits and scale of one kind of field.

    Parameters
    ----------
    cmap : str
        Matplotlib colormap name.
    vmin, vmax : float or None
        Default colour limits. None takes the limit from the data.
    log : bool, optional
        Logarithmic colour scale. Default False.
    label : str, optional
        Default colourbar label.
    """

    cmap: str
    vmin: float | None
    vmax: float | None
    log: bool = False
    label: str = ""

    def limits(self, vmin=None, vmax=None, data=None):
        """Return the colour limits, with the defaults where none are given.

        Parameters
        ----------
        vmin, vmax : float, optional
            Limits that override the defaults.
        data : array_like, optional
            Field to plot. A limit that is None both here and in the defaults is
            taken from its finite minimum or maximum.

        Returns
        -------
        tuple of float or None
            ``(vmin, vmax)``.
        """
        lo = self.vmin if vmin is None else vmin
        hi = self.vmax if vmax is None else vmax
        if data is not None and (lo is None or hi is None):
            finite = np.asarray(data, dtype=float)
            finite = finite[np.isfinite(finite)]
            lo = float(finite.min()) if lo is None else lo
            hi = float(finite.max()) if hi is None else hi
        return lo, hi

    def norm(self, vmin=None, vmax=None):
        """Return the matplotlib norm of the scale.

        Parameters
        ----------
        vmin, vmax : float, optional
            Limits that override the defaults.

        Returns
        -------
        matplotlib.colors.Normalize
            A `LogNorm` for a logarithmic scale, else a linear `Normalize`.
        """
        lo, hi = self.limits(vmin, vmax)
        return LogNorm(lo, hi) if self.log else Normalize(lo, hi)

    def kwargs(self, vmin=None, vmax=None):
        """Return the keyword arguments for `pcolormesh`, `contourf` or `imshow`.

        Parameters
        ----------
        vmin, vmax : float, optional
            Limits that override the defaults.

        Returns
        -------
        dict
            ``cmap`` and ``norm``.
        """
        return dict(cmap=self.cmap, norm=self.norm(vmin, vmax))

    def levels(self, n=25, vmin=None, vmax=None):
        """Return contour levels spanning the colour limits.

        Parameters
        ----------
        n : int, optional
            Number of levels. Default 25.
        vmin, vmax : float, optional
            Limits that override the defaults. Both limits must be known.

        Returns
        -------
        ndarray
            Levels evenly spaced on the scale (in log for a logarithmic scale).
        """
        lo, hi = self.limits(vmin, vmax)
        if self.log:
            levels = np.logspace(np.log10(lo), np.log10(hi), n)
        else:
            levels = np.linspace(lo, hi, n)
        # Exact end points, so that data clipped to the limits is filled.
        levels[0], levels[-1] = lo, hi
        return levels

    def ticks(self, vmin=None, vmax=None):
        """Return colourbar ticks: whole decades on a logarithmic scale.

        Parameters
        ----------
        vmin, vmax : float, optional
            Limits that override the defaults.

        Returns
        -------
        ndarray or None
            The decades between the limits for a logarithmic scale, None (the
            matplotlib default) for a linear one.
        """
        if not self.log:
            return None
        lo, hi = self.limits(vmin, vmax)
        return 10.0 ** np.arange(np.ceil(np.log10(lo) - 1e-9),
                                 np.floor(np.log10(hi) + 1e-9) + 1)

    def colorbar(self, mappable, **kw):
        """Add a colourbar with the label and ticks of the scale.

        Parameters
        ----------
        mappable : matplotlib.cm.ScalarMappable
            The plotted field, e.g. the result of `contourf`.
        **kw
            Passed to `matplotlib.figure.Figure.colorbar`; ``label`` and ``ticks``
            override those of the scale.

        Returns
        -------
        matplotlib.colorbar.Colorbar
            The colourbar.
        """
        norm = mappable.norm
        ticks = self.ticks(norm.vmin, norm.vmax)
        if ticks is None:
            ticks = MaxNLocator(6)  # round numbers, not the contour levels
        kw = {"label": self.label, "ticks": ticks} | kw
        if "ax" not in kw and "cax" not in kw:
            kw["ax"] = mappable.axes
        return mappable.axes.figure.colorbar(mappable, **kw)

    def clip(self, data, vmin=None, vmax=None):
        """Clip data to the colour limits, so that `contourf` fills every cell.

        Parameters
        ----------
        data : array_like
            Field to plot. NaN is kept.
        vmin, vmax : float, optional
            Limits that override the defaults.

        Returns
        -------
        ndarray
            The clipped field.
        """
        lo, hi = self.limits(vmin, vmax, data)
        return np.clip(np.asarray(data, dtype=float), lo, hi)

    def contourf(self, ax, x, y, data, n=25, vmin=None, vmax=None, **kw):
        """Draw filled contours of a field on the scale.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to draw on.
        x, y : array_like
            Coordinates, as for `matplotlib.axes.Axes.contourf`.
        data : array_like
            Field. It is clipped to the colour limits so that every cell is filled.
        n : int, optional
            Number of levels. Default 25.
        vmin, vmax : float, optional
            Limits that override the defaults.
        **kw
            Passed to `matplotlib.axes.Axes.contourf`.

        Returns
        -------
        matplotlib.contour.QuadContourSet
            The contour set, for a colourbar.
        """
        lo, hi = self.limits(vmin, vmax, data)
        return ax.contourf(x, y, self.clip(data, lo, hi), self.levels(n, lo, hi),
                           **self.kwargs(lo, hi), **kw)


def decade_limits(data, decades=4):
    """Return colour limits of whole decades for a field in its own units.

    Use for a logarithmic field whose units differ from those of the default
    limits, e.g. irradiance that is not normalised by the surface PAR.

    Parameters
    ----------
    data : array_like
        Field to plot.
    decades : int, optional
        Number of decades below the maximum. Default 4, as in `IRRADIANCE`.

    Returns
    -------
    dict
        ``vmin`` and ``vmax``, to pass on as keyword arguments.
    """
    top = np.ceil(np.log10(np.nanmax(data)))
    return dict(vmin=10.0 ** (top - decades), vmax=10.0 ** top)


ABSORPTION = ColourScale("viridis", 1e-4, 1e-1, log=True,
                         label="$a_{ph}$ (m$^{-1}$)")
"""Phytoplankton absorption a_ph(z, lambda) [m-1]."""

IRRADIANCE = ColourScale("magma", 1e-6, 1e-2, log=True,
                         label="$E(z,\\lambda)$ / PAR$(0^-)$ (nm$^{-1}$)")
"""Spectral irradiance normalised by PAR just below the surface [nm-1]."""

ATTENUATION = ColourScale("cividis", 0.0, 0.6, label="$K_d$ (m$^{-1}$)")
"""Diffuse attenuation K_d(z, lambda) [m-1]."""

PRODUCTION = ColourScale("Blues", 0.0, None,
                         label="NPP (mg C m$^{-3}$ h$^{-1}$)")
"""Primary production rate; the upper limit comes from the data."""

RATIO = ColourScale("RdBu_r", 0.0, 2.0)
"""Ratio of two quantities, centred on 1."""

CORRELATION = ColourScale("RdBu_r", -1.0, 1.0, label="correlation")
"""Correlation coefficient."""
