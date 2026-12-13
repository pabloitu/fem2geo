"""
Job: ternary
============
Plots focal mechanisms of a catalog on a ternary diagram of their P, T and B plunges,
one panel per group of events. Each panel can also show the summed Kostrov tensor of
its events and the averaged tensor of a model site as a mechanism, so the stress
regime of a model can be compared with the faulting style of a catalog.

Projections: ``kaverina`` (Lambert equal-area, Kaverina et al., 1996) or ``frohlich``
(gnomonic, Frohlich, 1992). The class regions follow the FMC diagram (Alvarez-Gomez,
2019): N, N-SS, SS-N, SS, SS-R, R-SS and R.

Config reference
----------------
job: ternary
data: path/to/catalog.csv           # one nodal plane per row
columns:                            # optional, CSV column names
  strike: strike1
  dip: dip1
  rake: rake1
  magnitude: mag                    # optional, sizes the markers
group_by: class                     # optional column, one panel per value
groups: [a, b]                      # optional subset and order of the groups
filter: "depth < 70"                # optional pandas query on the catalog
projection: kaverina                # kaverina | frohlich
kostrov: true                       # star at the summed Kostrov tensor of each panel

model: path/to/model.vtu            # optional, plots the site tensor as a mechanism
schema: adeli
tensor: stress
site:
  center: [x, y, z]
  radius: r

plot:
  title: "Focal mechanisms"
  ncols: 3
  panel_size: 3.2
  dpi: 200
  classes: true                     # class boundaries
  key: true                         # extra panel with the class names
  legend_size: 8
  points:
    alpha: 0.6
    size: 10                        # size of the smallest magnitude, or of all events
    size_max: 300                   # size = size * (1 + m - m_min) ** 2, capped here
  kostrov_style:
    marker: "*"
    s: 180
    edgecolor: "k"
  model_style:
    marker: "D"
    s: 80
    color: "white"
    edgecolor: "k"

output:
  dir: results/
  figure: ternary.png
  table: mechanisms.csv             # optional, plunges and class of every event

Example
-------
fem2geo config.yaml
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from fem2geo.internal.schema import ModelSchema
from fem2geo.model import Model
from fem2geo.plots import MODEL_COLORS, get_style, ternary_frame, ternary_points
from fem2geo.runner import resolve_output
from fem2geo.utils.tensor import (
    TENSOR_SYMBOL,
    eigenvectors,
    fmc_class,
    kostrov_tensor,
    pbt_axes,
    pbt_plunges,
)

log = logging.getLogger("fem2geoLogger")

COLUMNS = {"strike": "strike1", "dip": "dip1", "rake": "rake1", "magnitude": "mag"}
POINTS = {
    "alpha": 0.6,
    "size": 10.0,
    "size_max": 300.0,
    "edgecolor": "white",
    "linewidths": 0.3,
}
KOSTROV = {"marker": "*", "s": 180, "edgecolor": "k", "linewidths": 0.8, "zorder": 4}
MODEL = {
    "marker": "D",
    "s": 80,
    "color": "white",
    "edgecolor": "k",
    "linewidths": 1.0,
    "zorder": 5,
}


def parse(cfg, job_dir):
    plot = cfg.get("plot", {})
    projection = cfg.get("projection", "kaverina")
    if projection not in ("kaverina", "frohlich"):
        raise ValueError(
            f"Unknown projection '{projection}'. Use kaverina or frohlich."
        )
    params = {
        "data_path": (job_dir / cfg["data"]).resolve(),
        "columns": {**COLUMNS, **cfg.get("columns", {})},
        "group_by": cfg.get("group_by"),
        "groups": cfg.get("groups"),
        "filter": cfg.get("filter"),
        "projection": projection,
        "kostrov": cfg.get("kostrov", True),
        "model_path": None,
        "title": plot.get("title", ""),
        "ncols": plot.get("ncols", 3),
        "panel_size": plot.get("panel_size", 3.2),
        "dpi": plot.get("dpi", 200),
        "classes": plot.get("classes", True),
        "key": plot.get("key", True),
        "legend_size": plot.get("legend_size", 8),
        "points": {**POINTS, **plot.get("points", {})},
        "kostrov_style": get_style(KOSTROV, plot.get("kostrov_style", {})),
        "model_style": get_style(MODEL, plot.get("model_style", {})),
        "out": resolve_output(cfg, job_dir),
    }
    if "model" in cfg:
        params["model_path"] = (job_dir / cfg["model"]).resolve()
        params["schema"] = ModelSchema.load(
            cfg.get("schema", "adeli"), job_dir, lithostatic=cfg.get("lithostatic")
        )
        params["which"] = cfg.get("tensor", "stress")
        params["site"] = {
            "center": np.asarray(cfg["site"]["center"], dtype=float),
            "radius": cfg["site"]["radius"],
        }
    return params


def load(params):
    """
    Read the catalog, keep events with a nodal plane, and add P, T, B plunges and
    the mechanism class.

    Returns
    -------
    pandas.DataFrame
        Columns ``strike, dip, rake, magnitude, group, pP, pT, pB, cls``.
    """
    c = params["columns"]
    df = pd.read_csv(params["data_path"])
    if params["filter"]:
        df = df.query(params["filter"])
    for k in ("strike", "dip", "rake"):
        if c[k] not in df.columns:
            raise ValueError(
                f"Column '{c[k]}' not found. Available: {list(df.columns)}"
            )
    df = df[df[[c["strike"], c["dip"], c["rake"]]].notna().all(axis=1)]
    if df.empty:
        raise ValueError(f"No events with a nodal plane in {params['data_path']}")

    out = pd.DataFrame(
        {
            "strike": df[c["strike"]].to_numpy(float),
            "dip": df[c["dip"]].to_numpy(float),
            "rake": df[c["rake"]].to_numpy(float),
        }
    )
    mag = c.get("magnitude")
    out["magnitude"] = df[mag].to_numpy(float) if mag in df.columns else np.nan
    g = params["group_by"]
    out["group"] = df[g].astype(str).to_numpy() if g else "all"

    pl = pbt_plunges(pbt_axes(out.strike, out.dip, out.rake))
    out["pP"], out["pT"], out["pB"] = pl.T
    out["cls"] = fmc_class(pl)
    return out


def compute(ax, ev, color, params, model_pl=None):
    pts = params["points"]
    pl = ev[["pP", "pT", "pB"]].to_numpy()
    ternary_frame(ax, params["projection"], classes=params["classes"])

    order = np.argsort(ev.magnitude.fillna(0).to_numpy())
    if ev.magnitude.notna().any():
        m = ev.magnitude.to_numpy()
        size = pts["size"] * (1 + m - np.nanmin(m)) ** 2
        size = np.nan_to_num(np.minimum(size, pts["size_max"]), nan=pts["size"])
    else:
        size = np.full(len(ev), pts["size"])
    ternary_points(
        ax,
        pl[order],
        params["projection"],
        s=size[order],
        color=color,
        alpha=pts["alpha"],
        edgecolor=pts["edgecolor"],
        linewidths=pts["linewidths"],
        zorder=2,
    )

    if params["kostrov"]:
        K = kostrov_tensor(ev.strike, ev.dip, ev.rake)
        kp = pbt_plunges(eigenvectors(K[None])[0])
        ternary_points(
            ax, kp, params["projection"], **{"color": color, **params["kostrov_style"]}
        )
    if model_pl is not None:
        ternary_points(ax, model_pl, params["projection"], **params["model_style"])


def draw(ev, params, model_pl=None):
    groups = params["groups"] or list(dict.fromkeys(ev.group))
    n = len(groups) + int(params["key"])
    ncols = min(params["ncols"], n)
    nrows = -(-n // ncols)
    s = params["panel_size"]
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(s * ncols, 1.05 * s * nrows), squeeze=False
    )

    for i, (ax, g) in enumerate(zip(axs.flat, groups)):
        q = ev[ev.group == g]
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        if q.empty:
            log.warning(f"  group '{g}' has no events")
            ternary_frame(ax, params["projection"], classes=params["classes"])
        else:
            compute(ax, q, color, params, model_pl)
        name = "All events" if g == "all" else str(g)
        ax.set_title(f"{name} ({len(q)})", fontsize=params["legend_size"] + 2)
        counts = q.cls.value_counts()
        log.info(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))

    rest = list(axs.flat[len(groups) :])
    if params["key"] and rest:
        ax = rest.pop(0)
        ternary_frame(
            ax,
            params["projection"],
            classes=params["classes"],
            regions=True,
            fontsize=params["legend_size"],
        )
        handles = [Line2D([0], [0], lw=0, marker="o", color="0.5", label="Event")]
        if params["kostrov"]:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    lw=0,
                    marker="*",
                    markersize=12,
                    color="0.6",
                    markeredgecolor="k",
                    label="Kostrov sum",
                )
            )
        if model_pl is not None:
            st = params["model_style"]
            handles.append(
                Line2D(
                    [0],
                    [0],
                    lw=0,
                    marker=st.get("marker", "D"),
                    color=st.get("color", "white"),
                    markeredgecolor="k",
                    label=f"Model {TENSOR_SYMBOL.get(params['which'], '')}",
                )
            )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(handles),
            frameon=False,
            fontsize=params["legend_size"],
        )
        ax.set_title("Classes", fontsize=params["legend_size"] + 2)
    for ax in rest:
        ax.axis("off")

    if params["title"]:
        fig.suptitle(params["title"])
    fig.tight_layout()
    out = params["out"]
    fig.savefig(
        out["dir"] / out.get("figure", "ternary.png"),
        dpi=params["dpi"],
        bbox_inches="tight",
    )
    plt.close(fig)
    return fig


def run(cfg, job_dir):
    params = parse(cfg, job_dir)
    log.info(f"Loading {params['data_path']}")
    ev = load(params)
    log.info(f"  {len(ev)} events with a nodal plane")

    model_pl = None
    if params["model_path"] is not None:
        log.info(f"Loading {params['model_path']}")
        model = Model.from_file(params["model_path"], params["schema"])
        site = params["site"]
        sub = model.extract(site["center"], site["radius"])
        _, vec = sub.avg_principals(params["which"])
        model_pl = pbt_plunges(vec)
        log.info(f"  site {params['which']} class: {fmc_class(model_pl)[0]}")

    draw(ev, params, model_pl)
    out = params["out"]
    if "table" in out:
        ev.to_csv(out["dir"] / out["table"], index=False)
    log.info(f"Saved results in: {out['dir']}")
