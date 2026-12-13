"""
Synthetic strike-slip model with an analytic stress field, written with the array
names of a made-up solver ("toy") to show how a user schema maps them.

Stress in Pa, compression negative, z up, depth d = -z:

    sigma_v = -rho g d,  sigma_H = kH sigma_v,  sigma_h = kh sigma_v

with sigma_H trending AZ degrees from north. kH > 1 > kh gives a strike-slip regime
(sigma_1 = sigma_H, sigma_2 = sigma_v, sigma_3 = sigma_h).
"""

import numpy as np
import pyvista as pv

RHO, G = 2700.0, 9.81
KH, KHMIN = 1.6, 0.6
AZ = 30.0


def stress(z):
    """Stress tensors (N, 3, 3) at depths given by z (m, negative below surface)."""
    sv = -RHO * G * np.clip(-z, 0, None)
    a = np.radians(AZ)
    eH = np.array([np.sin(a), np.cos(a), 0.0])
    eh = np.array([np.cos(a), -np.sin(a), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return (
        (KH * sv)[:, None, None] * np.outer(eH, eH)
        + (KHMIN * sv)[:, None, None] * np.outer(eh, eh)
        + sv[:, None, None] * np.outer(ez, ez)
    )


def build(path, n=11):
    x = np.linspace(-5000.0, 5000.0, n)
    z = np.linspace(-10000.0, 0.0, n)
    grid = pv.StructuredGrid(
        *np.meshgrid(x, x, z, indexing="ij")
    ).cast_to_unstructured_grid()
    zc = grid.cell_centers().points[:, 2]
    s = stress(zc)
    for name, (i, j) in {
        "S_xx": (0, 0),
        "S_yy": (1, 1),
        "S_zz": (2, 2),
        "S_xy": (0, 1),
        "S_yz": (1, 2),
        "S_xz": (0, 2),
    }.items():
        grid.cell_data[name] = s[:, i, j]
    grid.cell_data["Pf"] = 1000.0 * G * np.clip(-zc, 0, None)
    grid.save(path)
    return grid


if __name__ == "__main__":
    build("../data/synthetic_strike_slip.vtu")
