import mplstereonet
import numpy as np

from fem2geo.utils.transform import line_enu2sphe, line_rake2sphe, ternary_xy

__all__ = [
    "get_style",
    "stereo_field",
    "stereo_line",
    "stereo_pole",
    "stereo_plane",
    "stereo_arrow",
    "stereo_slip_arrow",
    "stereo_contour",
    "stereo_axes",
    "stereo_axes_contour",
    "ternary_frame",
    "ternary_points",
]

MODEL_COLORS = [
    "#E63946",  # red
    "#2196F3",  # blue
    "#4CAF50",  # green
    "#FF9800",  # orange
    "#9C27B0",  # purple
    "#00BCD4",  # cyan
    "#FF5722",  # deep orange
    "#607D8B",  # blue-grey
]


def get_style(default, *overrides, drop=("show", "style"), **kw):
    """
    Merge style dicts into a matplotlib-ready kwargs dict.

    Parameters
    ----------
    default : dict
        Base style.
    *overrides : dict
        Successive override dicts (typically user config).
    drop : tuple of str
        Keys to strip from the result.
    **kw
        Final per-call overrides (e.g. ``marker="o"``).
    """
    out = dict(default)
    for o in overrides:
        out.update(o)
    out.update(kw)
    for k in drop:
        out.pop(k, None)
    return out


def stereo_field(
    ax, mesh_strikes, mesh_dips, values,
    cmap="viridis", vmin=None, vmax=None, levels=None,
    cbar=True, cbar_label=None, cbar_kwargs=None,
):
    """
    Draw a pre-computed scalar field on a stereonet as a pcolormesh.

    Parameters
    ----------
    ax : mplstereonet axes
    mesh_strikes, mesh_dips : numpy.ndarray
        Node grids from :func:`~fem2geo.utils.transform.grid_nodes`.
    values : numpy.ndarray
        Scalar values at cell centers, shape (n_dips, n_strikes).
    cmap : str
        Colormap name.
    vmin, vmax : float, optional
        Color scaling bounds.
    levels : int or sequence of float, optional
        Discrete bins. If int, creates ``levels`` evenly-spaced bins
        between ``vmin`` and ``vmax``. If a sequence, uses its values
        as bin edges directly. If None, draws a continuous colormap.
    cbar : bool
        If True, attach a colorbar to the figure. If False, only draw
        the pcolormesh and return the mappable.
    cbar_label : str, optional
        Colorbar label.
    cbar_kwargs : dict, optional
        Extra kwargs forwarded to ``fig.colorbar``.

    Returns
    -------
    mappable
        The pcolormesh mappable.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    norm = None
    edges = None
    if levels is not None:
        if isinstance(levels, int):
            edges = np.linspace(vmin, vmax, levels + 1)
        else:
            edges = np.asarray(levels, dtype=float)
        norm = BoundaryNorm(edges, plt.get_cmap(cmap).N)

    lon, lat = mplstereonet.pole(mesh_strikes, mesh_dips)
    if norm is not None:
        m = ax.pcolormesh(lon, lat, values, cmap=cmap, shading="auto",
                          norm=norm)
    else:
        m = ax.pcolormesh(lon, lat, values, cmap=cmap, shading="auto",
                          vmin=vmin, vmax=vmax)
    if cbar:
        defaults = {"shrink": 0.6, "pad": 0.08}
        if edges is not None:
            defaults["ticks"] = edges
        defaults.update(cbar_kwargs or {})
        ax.get_figure().colorbar(m, ax=ax, label=cbar_label or "", **defaults)
    return m


def _unpack_args(first, second, kind):
    first = np.asarray(first, dtype=float)
    if second is None:
        if first.ndim == 0:
            raise ValueError(f"{kind[1]} required for scalar {kind[0]}.")
        packed = np.atleast_2d(first)
        return packed[:, 0], packed[:, 1]
    return np.atleast_1d(first), np.atleast_1d(np.asarray(second, dtype=float))


def stereo_line(ax, plunge, azimuth=None, label=None, **kwargs):
    """
    Plot line elements on a stereonet. Accepts separate arrays or
    a packed (N, 2) array.
    """
    plunge, azimuth = _unpack_args(plunge, azimuth, ("plunge", "azimuth"))
    ax.line(plunge, azimuth, label=label, **kwargs)


def stereo_pole(ax, strike, dip=None, label=None, **kwargs):
    """
    Plot poles to planes on a stereonet. Accepts separate arrays
    or a packed (N, 2) array.
    """
    strike, dip = _unpack_args(strike, dip, ("strike", "dip"))
    ax.pole(strike, dip, label=label, **kwargs)


def stereo_plane(ax, strike, dip=None, label=None, **kwargs):
    """
    Plot great circles on a stereonet. Accepts separate arrays or
    a packed (N, 2) array.
    """
    strike, dip = _unpack_args(strike, dip, ("strike", "dip"))
    for i in range(len(strike)):
        ax.plane(strike[i], dip[i], label=label if i == 0 else None, **kwargs)


def stereo_arrow(
    ax, from_xy, to_xy,
    color="k", arrowsize=1.0, linewidth=1.0, alpha=1.0,
    label=None, **kwargs,
):
    """Plot a directed arrow on a stereonet between two projected points."""
    ax.annotate(
        "",
        xy=to_xy,
        xytext=from_xy,
        arrowprops=dict(
            arrowstyle="->,head_length={0},head_width={1}".format(
                0.4 * arrowsize, 0.25 * arrowsize,
            ),
            color=color,
            lw=linewidth,
            alpha=alpha,
        ),
        label=label,
        **kwargs,
    )


def stereo_slip_arrow(
    ax, strike, dip, signed_rake,
    color="k", arrowsize=1.0, linewidth=1.0, length=0.08, label=None,
):
    """
    Draw slip direction arrows on a stereonet for fault planes.

    Each arrow is anchored at the slip line's stereonet position and points toward
    the pole for reverse sense (rake > 0) or away for normal sense (rake < 0),
    following the Aki & Richards convention.

    Parameters
    ----------
    ax : mplstereonet axes
    strike, dip : float or array-like
        Fault plane orientation(s) in degrees.
    signed_rake : float or array-like
        Signed rake in degrees (Aki & Richards, (-180, 180]).
    color : str
    arrowsize : float
        Scales arrow head size.
    linewidth : float
    length : float
        Arrow length in projected stereonet coordinates (radians).
    label : str, optional
        Applied only to the first arrow.
    """
    strike = np.atleast_1d(np.asarray(strike, dtype=float))
    dip = np.atleast_1d(np.asarray(dip, dtype=float))
    signed_rake = np.atleast_1d(np.asarray(signed_rake, dtype=float))

    for i in range(len(strike)):
        if np.isnan(signed_rake[i]):
            continue

        plunge, azm = line_rake2sphe(strike[i], dip[i], signed_rake[i] % 180.0)

        sx, sy = mplstereonet.line(plunge, azm)
        sx, sy = sx[0], sy[0]
        px, py = mplstereonet.pole(strike[i], dip[i])
        px, py = px[0], py[0]

        dist = np.hypot(px - sx, py - sy)
        if dist < 1e-12:
            continue

        dx, dy = (px - sx) / dist, (py - sy) / dist
        if signed_rake[i] < 0:
            dx, dy = -dx, -dy

        stereo_arrow(ax, (sx, sy), (sx + length * dx, sy + length * dy),
                     color=color, arrowsize=arrowsize, linewidth=linewidth,
                     label=label if i == 0 else None)


def stereo_contour(
    ax, plunge, azimuth=None,
    color="k", levels=4, sigma=2, linewidth=1.0, **kwargs,
):
    """
    Plot kernel density contour lines of line elements on a stereonet.
    Accepts separate arrays or a packed (N, 2) array.
    """
    plunge, azimuth = _unpack_args(plunge, azimuth, ("plunge", "azimuth"))
    ax.density_contour(
        plunge, azimuth, measurement="lines", colors=color,
        levels=levels, sigma=sigma, linewidths=linewidth, **kwargs,
    )


def stereo_axes(ax, vecs, style, labels=None, markers=("o", "s", "v")):
    """
    Plot a 3-axis frame on a stereonet as line markers.

    Parameters
    ----------
    ax : mplstereonet axes
    vecs : numpy.ndarray
        Either (3, 3) for a single frame or (N, 3, 3) for N frames.
        Axes are stored as columns: ``vecs[..., :, i]`` is the i-th axis.
    style : dict
        Base style. Marker is overridden per axis.
    labels : tuple of str, optional
        Three labels for the legend.
    markers : tuple of str
        Markers for axes 1, 2, 3. Defaults to circle, square, triangle.
    """
    vecs = np.asarray(vecs)
    if vecs.ndim == 2:
        vecs = vecs[None, :, :]
    for i in range(3):
        p, a = line_enu2sphe(vecs[:, :, i])
        label = labels[i] if labels is not None else None
        stereo_line(ax, p, a, label=label, **{**style, "marker": markers[i]})


def stereo_axes_contour(ax, vecs, style):
    """
    Plot a 3-axis frame on a stereonet as density contours.

    Parameters
    ----------
    ax : mplstereonet axes
    vecs : numpy.ndarray
        Either (3, 3) for a single frame or (N, 3, 3) for N frames.
        Axes are columns: ``vecs[..., :, i]`` is the i-th axis.
    style : dict
        Contour style (color, levels, sigma, linewidth).
    """
    vecs = np.asarray(vecs)
    if vecs.ndim == 2:
        vecs = vecs[None, :, :]
    for i in range(3):
        p, a = line_enu2sphe(vecs[:, :, i])
        stereo_contour(ax, p, a, **style)

TERNARY_CORNERS = {
    "Normal": (90, 0, 0), "Reverse": (0, 90, 0), "Strike-slip": (0, 0, 90)
}
TERNARY_REGIONS = {
    "N": (52, 34, 18), "N-SS": (52, 18, 34), "SS-N": (34, 18, 52), "SS": (8, 5, 80),
    "SS-R": (18, 34, 52), "R-SS": (18, 52, 34), "R": (34, 52, 18),
}


def ternary_frame(ax, projection="kaverina", classes=True, regions=False, pure=67.5,
                  fontsize=8, n=90):
    """
    Draw the octant of a mechanism ternary diagram.

    The outline is where one of the P, T, B plunges is zero. With ``classes`` the
    boundaries of :func:`fem2geo.utils.tensor.fmc_class` are drawn in white: a small
    circle at ``pure`` degrees around each corner and the three lines of two equal
    plunges through the centre.

    Parameters
    ----------
    ax : matplotlib axes
    projection : str
        ``"kaverina"`` or ``"frohlich"``, see
        :func:`~fem2geo.utils.transform.ternary_xy`.
    classes : bool
        Draw the class boundaries.
    regions : bool
        Write the class names inside their regions.
    pure : float
        Plunge in degrees of the pure-class boundary.
    fontsize : float
        Corner and region label size.
    n : int
        Points per boundary curve.

    Returns
    -------
    numpy.ndarray, shape (M, 2)
        Outline of the octant in diagram coordinates.
    """
    e = np.linspace(0.0, 90.0, n)
    out = []
    for i, j in ((0, 1), (2, 0), (1, 2)):
        pl = np.zeros((n, 3))
        pl[:, i], pl[:, j] = e, 90.0 - e
        out.append(np.c_[ternary_xy(pl, projection)])
    out = np.vstack(out)

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(out[:, 0].min() - 0.15, out[:, 0].max() + 0.15)
    ax.set_ylim(out[:, 1].min() - 0.25, out[:, 1].max() + 0.25)
    ax.fill(out[:, 0], out[:, 1], color="0.9", zorder=0)
    ax.plot(np.r_[out[:, 0], out[0, 0]], np.r_[out[:, 1], out[0, 1]], color="0.4",
            lw=0.8, zorder=1)

    if classes:
        g = np.linspace(0.0, np.pi / 2, n)
        cp = np.cos(np.radians(pure))
        for i in range(3):
            pl = np.zeros((n, 3))
            pl[:, i] = pure
            others = [j for j in range(3) if j != i]
            pl[:, others] = np.degrees(np.arcsin(cp * np.c_[np.cos(g), np.sin(g)]))
            ax.plot(*ternary_xy(pl, projection), color="white", lw=1.0, zorder=1)
        a = np.linspace(0.0, 45.0, n)
        c = np.clip(1 - 2 * np.sin(np.radians(a)) ** 2, 0, 1)
        c = np.degrees(np.arcsin(np.sqrt(c)))
        for i in range(3):
            pl = np.c_[a, a, a]
            pl[:, i] = c
            ax.plot(*ternary_xy(pl, projection), color="white", lw=1.0, zorder=1)

    for name, pl in TERNARY_CORNERS.items():
        x, y = ternary_xy(pl, projection)
        top = name == "Strike-slip"
        ax.text(x[0], y[0] + (0.07 if top else -0.09), name, ha="center",
                va="bottom" if top else "top", fontsize=fontsize, color="0.35")
    if regions:
        for name, pl in TERNARY_REGIONS.items():
            x, y = ternary_xy(pl, projection)
            ax.text(x[0], y[0], name, ha="center", va="center", fontsize=fontsize,
                    color="0.25")
    return out


def ternary_points(ax, plunges, projection="kaverina", **kwargs):
    """
    Scatter mechanisms on a ternary diagram from their (P, T, B) plunges.

    Keyword arguments go to ``ax.scatter``.
    """
    x, y = ternary_xy(plunges, projection)
    return ax.scatter(x, y, **kwargs)
