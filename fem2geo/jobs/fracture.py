"""
Job: fracture
=============
Compares fracture orientation measurements with the principal directions
predicted by a FEM model at a given site. Plots fracture poles and model
principal directions together on a stereonet.

Config reference
----------------
job: fracture
schema: adeli                       # built-in schema name (default: adeli)
tensor: stress                      # stress | stress_dev | strain | strain_rate
                                    # strain_plastic | strain_elastic

model: path/to/model.vtu            # relative to this config file

site:
  center: [x, y, z]
  radius: r
  data: path/to/fractures.csv

plot:
  title: "Model vs field data"
  figsize: [8, 8]
  dpi: 200
  legend_size: 8
  legend_loc: "best"
  principals:                       # model average (always shown)
    color: "red"
    markersize: 8
  cell_principals:                  # per-cell directions (default: show=false)
    show: false
    style: scatter
    color: "grey"
    markersize: 3
    alpha: 0.3
  poles:                            # data pole overlay
    color: "blue"
    marker: "+"
    markersize: 6
    alpha: 0.8

output:
  dir: results/
  figure: fracture.png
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
from fem2geo.plots import (
    MODEL_COLORS, get_style, stereo_axes, stereo_axes_contour, stereo_pole,
)
from fem2geo.runner import resolve_output
from fem2geo.utils.tensor import TENSOR_LABELS

log = logging.getLogger("fem2geoLogger")

AVG = {"color": MODEL_COLORS[0], "markersize": 8, "markeredgecolor": "k"}
CELL = {"color": "grey", "markersize": 3, "alpha": 0.3}
CONTOUR = {"color": "grey", "levels": 4, "sigma": 2.0, "linewidth": 1.0}
POLES = {"color": MODEL_COLORS[1], "markersize": 6, "alpha": 0.8, "marker": "+"}

MARKERS = ("o", "s", "v")


def parse_common(cfg, job_dir):
    plot = cfg.get("plot", {})
    avg = plot.get("principals", {})
    cell = plot.get("cell_principals", {})
    poles = plot.get("poles", {})
    cell_style = cell.get("style", "scatter")
    cell_base = CONTOUR if cell_style == "contour" else CELL
    which = cfg.get("tensor", "stress")

    return {
        "schema": ModelSchema.load(
            cfg.get("schema", "adeli"), job_dir, lithostatic=cfg.get("lithostatic")
        ),
        "model_path": (job_dir / cfg["model"]).resolve(),
        "job_dir": job_dir,
        "which": which,
        "labels": TENSOR_LABELS[which],
        "title": plot.get("title", "Model vs fracture data"),
        "figsize": plot.get("figsize", [8, 8]),
        "dpi": plot.get("dpi", 200),
        "legend_size": plot.get("legend_size", 8),
        "legend_loc": plot.get("legend_loc", "best"),
        "avg_style": get_style(AVG, avg),
        "cell_show": cell.get("show", False),
        "cell_style": cell_style,
        "cell_props": get_style(cell_base, cell),
        "pole_style": get_style(POLES, poles),
        "out": resolve_output(cfg, job_dir),
    }


def parse_site(entry, job_dir):
    site = dict(entry)
    site["center"] = np.asarray(site["center"], dtype=float)
    site["poles"] = load_structural_csv((job_dir / site["data"]).resolve())
    return site


def parse(cfg, job_dir):
    params = parse_common(cfg, job_dir)
    params["site"] = parse_site(cfg["site"], job_dir)
    return params


def compute(ax, model, site, params, cbar=True):
    legend = []
    labels = params["labels"]
    ps = params["pole_style"]

    if params["cell_show"]:
        if params["which"] == "stress":
            vecs = np.stack([model.dir_s1, model.dir_s2, model.dir_s3], axis=-1)
        else:
            vecs = model.eigenvectors(params["which"])
        if params["cell_style"] == "contour":
            stereo_axes_contour(ax, vecs, params["cell_props"])
        else:
            stereo_axes(ax, vecs, params["cell_props"])

    _, vec = model.avg_principals(params["which"])
    stereo_axes(ax, vec, params["avg_style"], labels=labels)

    legend.extend([
        Line2D([0], [0], color="k", lw=0, marker=MARKERS[i], label=labels[i])
        for i in range(3)
    ])

    if params["cell_show"]:
        color = params["cell_props"].get("color", "grey")
        legend.append(
            Line2D([0], [0], color=color, lw=0, marker=".",
                   alpha=0.3, label="Cell Directions")
        )

    fd = site["poles"]
    stereo_pole(ax, fd.planes[:, 0], fd.planes[:, 1], **ps)
    legend.append(
        Line2D([0], [0], color=ps.get("color", POLES["color"]), lw=0,
               marker=ps.get("marker", "+"), label="poles")
    )

    return legend


def draw(model, site, params):
    fig = plt.figure(figsize=params["figsize"])
    ax = fig.add_subplot(111, projection="stereonet")
    ax.grid(True)

    legend = compute(ax, model, site, params)

    ax.legend(handles=legend, prop={"size": params["legend_size"]},
              loc=params["legend_loc"])
    ax.set_title(params["title"], y=1.08)

    out = params["out"]
    fig.savefig(out["dir"] / out.get("figure", "fracture.png"),
                dpi=params["dpi"], bbox_inches="tight")
    plt.close(fig)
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