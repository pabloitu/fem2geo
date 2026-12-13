"""
Figures of the documentation that are not produced by a tutorial config directly:
the landing-page overview and the projection maps. Run from the repository root:

    python docs/scripts/make_figures.py
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mplstereonet  # noqa: F401
import numpy as np
import pyvista as pv

from fem2geo import Model
from fem2geo.plots import stereo_axes
from fem2geo.runner import run

out = Path("docs/source/_static")
tut = Path("tutorials")


def projections():
    tmp = Path(tempfile.mkdtemp())
    for name in ("catalog", "slab", "topo"):
        run(tut / "7_data_to_fem_space" / f"project_{name}.yaml", output_dir=tmp)
    files = {
        "catalog": "catalog_fem_space.vtp",
        "slab": "slab_fem_space.vtu",
        "topo": "topo_fem_space.vtp",
    }
    for name, f in files.items():
        m = pv.read(str(tmp / f))
        p = m.points
        fig, ax = plt.subplots(figsize=(5.5, 5))
        if name == "catalog":
            sc = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=2, cmap="viridis")
        else:
            sc = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=1, cmap="terrain"
                            if name == "topo" else "viridis", rasterized=True)
        fig.colorbar(sc, ax=ax, label="z (km)", shrink=0.8)
        ax.plot(0, 0, "k+", ms=12, mew=2)
        ax.set_aspect("equal")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        fig.tight_layout()
        fig.savefig(out / "tutorials" / f"projection_{name}.png", dpi=110)
        plt.close(fig)


def overview():
    model = Model.from_file(tut / "data" / "reverse_fault.vtu", "adeli3")
    center, radius = np.array([8000.0, 6000.0, -2000.0]), 600.0
    sl = model.grid.slice(normal="y", origin=center)
    tri = sl.triangulate()
    pts = tri.points
    faces = tri.faces.reshape(-1, 4)[:, 1:]

    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_axes([0.05, 0.12, 0.52, 0.8])
    val = np.log10(np.clip(np.asarray(tri.cell_data["plastic_eff"]), 1e-6, None))
    tc = ax.tripcolor(pts[:, 0] / 1e3, pts[:, 2] / 1e3, faces, val, cmap="magma")
    fig.colorbar(tc, ax=ax, label=r"$\log_{10}$ effective plastic strain", shrink=0.8)
    ax.add_patch(plt.Circle((center[0] / 1e3, center[2] / 1e3), radius / 1e3,
                            fill=False, color="cyan", lw=2))
    ax.set_aspect("equal")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("z (km)")
    ax.set_title("Reverse fault model, section y = 6 km, and a site")

    sub = model.extract(center, radius)
    ax2 = fig.add_axes([0.62, 0.1, 0.34, 0.8], projection="stereonet")
    vecs = np.stack([sub.dir_s1, sub.dir_s2, sub.dir_s3], axis=-1)
    stereo_axes(ax2, vecs, {"color": "grey", "markersize": 2, "alpha": 0.3})
    _, v = sub.avg_principals("stress")
    stereo_axes(ax2, v, {"color": "red", "markersize": 10, "markeredgecolor": "k"},
                labels=(r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"))
    ax2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    ax2.set_title("Principal stress directions at the site", y=1.08)
    fig.savefig(out / "overview.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    projections()
    overview()
