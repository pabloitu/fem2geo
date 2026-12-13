"""
Job: tendency
=============
Plots a resolved-stress index on a stereonet for one model and one site, using
the volume-averaged stress of the site. The average principal directions are
placed on the field. An optional dataset (fractures or faults) can be drawn as
poles on top, and an optional cross-plot of dilation v. slip tendency can be saved.

Variants (effective stresses, compression positive, pore pressure ``pf``):

- ``slip``: slip tendency Ts = tau / sigma_n' (Morris et al., 1996). Compared with
  the friction coefficient, Ts >= mu marks critically stressed planes. With
  ``normalize: true`` the field is Ts / Ts_max, which ranks orientations within
  one stress state only.
- ``dilation``: dilation tendency Td = (s1 - sn) / (s1 - s3) (Ferrill et al.,
  1999), range [0, 1], independent of pore pressure.
- ``summarized``: T_SD = Ts + Td (Jolie et al., 2016). Diverges as sigma_n' -> 0.
- ``pressure_to_slip``: sigma_n' - tau / mu, the pore pressure increase that brings
  a cohesionless plane to Coulomb slip. Negative values are beyond failure.

Ts and T_SD are infinite on planes with non-compressive effective normal stress.
They are drawn with the top colour of the colorbar and reported in the log.

Config reference
----------------
job: tendency
schema: adeli                       # built-in schema name (default: adeli)
variant: slip                       # slip | dilation | summarized | pressure_to_slip
pore_pressure: 0.0                  # positive, in stress units
friction: 0.6                       # pressure_to_slip, and the cross-plot reference
normalize: false                    # slip only: Ts / Ts_max
lithostatic:                        # optional, for outputs without lithostatic load
  density: 2700                     # kg/m3, sigma_zz = -rho g depth
  k0: 1.0                           # horizontal / vertical reference stress ratio
  z_surface: 0.0                    # model length units
  length_unit: m                    # m | km
  stress_unit: MPa                  # Pa | kPa | MPa

model: path/to/model.vtu            # relative to this config file

site:
  center: [x, y, z]
  radius: r
  data: path/to/data.csv            # optional fracture or fault CSV

plot:
  title: "Slip tendency"            # optional, auto-generated if empty
  figsize: [8, 8]
  dpi: 200
  legend_size: 8
  legend_loc: "best"
  stress_values: false              # append σ1, σ3, φ to the title
  crossplot: false                  # also save a Td v. Ts cross-plot
  principals:                       # model average (always shown)
    color: "white"
    markersize: 8
  poles:                            # data pole overlay (fractures or faults)
    color: "black"
    marker: "+"
    markersize: 5
    alpha: 0.7
  colorbar:
    cmap: "viridis"
    levels: 10                      # int (n bins) or list of bin edges
    vmin: 0.0                       # optional, default depends on the variant
    vmax: 1.0
    shrink: 0.6
    pad: 0.08
    orientation: "vertical"

output:
  dir: results/
  figure: tendency.png
  crossplot: tendency_crossplot.png
  vtu: extract.vtu

Example
-------
fem2geo config.yaml
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fem2geo.internal.io import load_structural_csv
from fem2geo.internal.schema import ModelSchema
from fem2geo.model import Model
from fem2geo.plots import get_style, stereo_field, stereo_axes, stereo_pole
from fem2geo.runner import resolve_output
from fem2geo.utils.tensor import (
    slip_tendency,
    dilation_tendency,
    summarized_tendency,
    pressure_to_slip,
)
from fem2geo.utils.transform import grid_nodes, grid_centers

log = logging.getLogger("fem2geoLogger")

AVG = {"color": "white", "markersize": 8, "markeredgecolor": "k"}
POLES = {"color": "black", "markersize": 5, "alpha": 0.7, "marker": "+"}
CBAR = {
    "cmap": "magma",
    "levels": None,
    "vmin": None,
    "vmax": None,
    "shrink": 0.6,
    "pad": 0.08,
    "orientation": "vertical",
}

LABELS = (r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$")
MARKERS = ("o", "s", "v")

VARIANTS = ("slip", "dilation", "summarized", "pressure_to_slip")

CBAR_LABELS = {
    "slip": r"Slip tendency $T_s$",
    "slip_norm": r"Normalized slip tendency $T_s / T_{s,max}$",
    "dilation": r"Dilation tendency $T_d$",
    "summarized": r"Summarized tendency $T_{SD} = T_s + T_d$",
    "pressure_to_slip": r"Pressure to slip $\sigma_n' - \tau / \mu$",
}

TITLES = {
    "slip": "Slip tendency",
    "slip_norm": "Normalized slip tendency",
    "dilation": "Dilation tendency",
    "summarized": "Summarized tendency",
    "pressure_to_slip": "Pressure to slip",
}

LIMITS = {
    "slip": (0.0, 1.0),
    "slip_norm": (0.0, 1.0),
    "dilation": (0.0, 1.0),
    "summarized": (0.0, 2.0),
    "pressure_to_slip": (None, None),
}


def parse_common(cfg, job_dir):
    plot = cfg.get("plot", {})
    variant = cfg.get("variant", "slip")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Valid: {list(VARIANTS)}")
    normalize = bool(cfg.get("normalize", False))
    key = "slip_norm" if variant == "slip" and normalize else variant

    cbar = {**CBAR, **plot.get("colorbar", {})}
    lo, hi = LIMITS[key]
    cbar["vmin"] = lo if cbar["vmin"] is None else cbar["vmin"]
    cbar["vmax"] = hi if cbar["vmax"] is None else cbar["vmax"]
    if variant == "pressure_to_slip" and "cmap" not in plot.get("colorbar", {}):
        cbar["cmap"] = "RdBu"

    return {
        "schema": ModelSchema.load(
            cfg.get("schema", "adeli"), job_dir, lithostatic=cfg.get("lithostatic")
        ),
        "model_path": (job_dir / cfg["model"]).resolve(),
        "job_dir": job_dir,
        "variant": variant,
        "key": key,
        "normalize": normalize,
        "pf": float(cfg.get("pore_pressure", 0.0)),
        "friction": float(cfg.get("friction", 0.6)),
        "cbar_label": CBAR_LABELS[key],
        "title": plot.get("title", ""),
        "figsize": plot.get("figsize", [8, 8]),
        "dpi": plot.get("dpi", 200),
        "legend_size": plot.get("legend_size", 8),
        "legend_loc": plot.get("legend_loc", "best"),
        "stress_values": plot.get("stress_values", False),
        "crossplot": plot.get("crossplot", False),
        "n_strikes": plot.get("n_strikes", 180),
        "n_dips": plot.get("n_dips", 45),
        "avg_style": get_style(AVG, plot.get("principals", {})),
        "pole_style": get_style(POLES, plot.get("poles", {})),
        "cbar_opts": cbar,
        "out": resolve_output(cfg, job_dir),
    }


def parse_site(entry, job_dir):
    site = dict(entry)
    site["center"] = np.asarray(site["center"], dtype=float)
    if "data" in entry:
        site["poles"] = load_structural_csv((job_dir / entry["data"]).resolve())
    else:
        site["poles"] = None
    return site


def parse(cfg, job_dir):
    params = parse_common(cfg, job_dir)
    params["site"] = parse_site(cfg["site"], job_dir)
    return params


def field(sigma, strikes, dips, params):
    """
    Evaluate the configured variant on planes.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes, dips : array-like
        Plane orientations in degrees.
    params : dict
        Parsed job parameters (``variant``, ``pf``, ``friction``, ``normalize``).

    Returns
    -------
    numpy.ndarray
    """
    v, pf = params["variant"], params["pf"]
    if v == "slip":
        return slip_tendency(sigma, strikes, dips, pf=pf, normalize=params["normalize"])
    if v == "dilation":
        return dilation_tendency(sigma, strikes, dips)
    if v == "summarized":
        return summarized_tendency(sigma, strikes, dips, pf=pf)
    return pressure_to_slip(sigma, strikes, dips, pf=pf, friction=params["friction"])


def compute(ax, model, site, params, cbar=True):
    legend = []
    ps = params["pole_style"]
    cb = params["cbar_opts"]

    avg_stress = model.avg_tensor("stress")
    ms, md = grid_nodes(params["n_strikes"], params["n_dips"])
    cs, cd = grid_centers(ms, md)
    vals = field(avg_stress, cs.ravel(), cd.ravel(), params).reshape(cs.shape)

    s3 = -np.linalg.eigvalsh(avg_stress)[2] - params["pf"]
    if s3 <= 0:
        log.warning(
            f"  least compressive effective stress is {s3:.3g} (not compressive). "
            "If the model holds only the tectonic perturbation, set 'lithostatic'."
        )
    n_inf = np.isinf(vals).sum()
    if n_inf:
        log.warning(
            f"  {n_inf / vals.size:.0%} of orientations have non-compressive "
            f"effective normal stress (infinite {params['variant']} tendency)"
        )
    if np.all(np.isnan(vals)):
        log.warning(f"  {params['key']} undefined for this stress state")

    vmin, vmax = cb["vmin"], cb["vmax"]
    if vmin is None or vmax is None:
        lim = float(np.nanmax(np.abs(vals[np.isfinite(vals)])))
        vmin, vmax = -lim, lim
        cb["vmin"], cb["vmax"] = vmin, vmax
    vals = np.where(np.isposinf(vals), vmax, vals)
    over = np.nanmax(vals) > vmax
    under = np.nanmin(vals) < vmin
    extend = {(0, 0): "neither", (1, 0): "max", (0, 1): "min", (1, 1): "both"}

    mappable = stereo_field(
        ax, ms, md, np.clip(vals, vmin, vmax),
        cmap=cb["cmap"],
        vmin=vmin, vmax=vmax,
        levels=cb["levels"],
        cbar=cbar,
        cbar_label=params["cbar_label"],
        cbar_kwargs={"shrink": cb["shrink"], "pad": cb["pad"],
                     "orientation": cb["orientation"],
                     "extend": extend[(int(over or n_inf > 0), int(under))]},
    )

    _, vec = model.avg_principals("stress")
    stereo_axes(ax, vec, params["avg_style"], labels=LABELS)

    legend.extend([
        Line2D([0], [0], color=params["avg_style"].get("color", "white"),
               markeredgecolor="k", lw=0, marker=MARKERS[i], label=LABELS[i])
        for i in range(3)
    ])

    if site["poles"] is not None:
        fd = site["poles"]
        stereo_pole(ax, fd.planes[:, 0], fd.planes[:, 1], **ps)
        legend.append(
            Line2D([0], [0], color=ps.get("color", "black"), lw=0,
                   marker=ps.get("marker", "+"), label="poles")
        )

    return legend


def crossplot(model, site, params):
    """
    Cross-plot of dilation tendency v. slip tendency (Ferrill et al., 2020).

    All grid orientations are drawn in grey, coloured by dip, and data planes on
    top. The friction coefficient is marked as a vertical line.
    """
    S = model.avg_tensor("stress")
    pf = params["pf"]
    ms, md = grid_nodes(params["n_strikes"], params["n_dips"])
    cs, cd = grid_centers(ms, md)
    ts = slip_tendency(S, cs.ravel(), cd.ravel(), pf=pf)
    td = dilation_tendency(S, cs.ravel(), cd.ravel())
    ok = np.isfinite(ts)

    fig, ax = plt.subplots(figsize=(6, 5))
    m = ax.scatter(ts[ok], td[ok], c=cd.ravel()[ok], s=4, cmap="cividis", alpha=0.6)
    fig.colorbar(m, ax=ax, label="Dip (°)")
    if site["poles"] is not None:
        p = site["poles"].planes
        ax.scatter(
            slip_tendency(S, p[:, 0], p[:, 1], pf=pf),
            dilation_tendency(S, p[:, 0], p[:, 1]),
            color=params["pole_style"].get("color", "black"), s=20, label="data",
        )
    ax.axvline(params["friction"], color="r", ls="--", lw=1,
               label=rf"$\mu = {params['friction']}$")
    ax.set_xlim(0, max(1.0, 1.1 * np.nanmax(ts[ok])) if ok.any() else 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Slip tendency $T_s$")
    ax.set_ylabel(r"Dilation tendency $T_d$")
    ax.legend(loc="lower right", fontsize=params["legend_size"])
    if (~ok).any():
        ax.set_title(f"{(~ok).mean():.0%} of orientations with $T_s = \\infty$")

    out = params["out"]
    fig.savefig(out["dir"] / out.get("crossplot", "tendency_crossplot.png"),
                dpi=params["dpi"], bbox_inches="tight")
    plt.close(fig)
    return fig


def draw(model, site, params):
    fig = plt.figure(figsize=params["figsize"])
    ax = fig.add_subplot(111, projection="stereonet")
    ax.grid(True)
    ax.set_azimuth_ticks([])

    legend = compute(ax, model, site, params, cbar=True)

    val, _ = model.avg_principals("stress")
    title = params["title"] or TITLES[params["key"]]
    if params["stress_values"]:
        phi = float((val[1] - val[2]) / (val[0] - val[2]))
        title = (
            f"{title}\n"
            rf"$\sigma_1={val[0]:.4g}$, "
            rf"$\sigma_3={val[2]:.4g}$, "
            rf"$\phi={phi:.2f}$"
        )
    ax.set_title(title, y=1.05)

    ax.legend(handles=legend, prop={"size": params["legend_size"]},
              loc=params["legend_loc"])

    out = params["out"]
    fig.savefig(out["dir"] / out.get("figure", "tendency.png"),
                dpi=params["dpi"], bbox_inches="tight")
    plt.close(fig)
    if params["crossplot"]:
        crossplot(model, site, params)
    return fig


def run(cfg, job_dir):
    params = parse(cfg, job_dir)
    site = params["site"]

    log.info(f"Loading {params['model_path']}")
    model = Model.from_file(params["model_path"], params["schema"])
    sub = model.extract(site["center"], site["radius"])
    log.info(f"  {sub.n_cells} cells in site")

    draw(sub, site, params)

    out = params["out"]
    if "vtu" in out:
        sub.save(out["dir"] / out["vtu"])

    log.info(f"Saved results in: {out['dir']}")
