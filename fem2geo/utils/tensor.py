import numpy as np

from fem2geo.utils import transform as tr


__all__ = [
    "unpack_voigt6",
    "unpack_components",
    "eigenvalues",
    "eigenvectors",
    "rot_tensor",
    "validate_normals",
    "reconstruct_from_principals",
    "resolved_shear_enu",
    "resolved_rake",
    "mohr_ts_max",
    "slip_tendency",
    "dilation_tendency",
    "summarized_tendency",
    "pressure_to_slip",
    "kostrov_tensor",
    "axes_misfit",
    "pbt_axes",
    "pbt_plunges",
    "fmc_class",
]

# Voigt ordering: [xx, yy, zz, xy, yz, zx] -> (i, j) symmetric tensor
_VOIGT_MAP = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]

# component label -> (i, j)
_COMP_IDX = {
    "xx": (0, 0), "yy": (1, 1), "zz": (2, 2),
    "xy": (0, 1), "yz": (1, 2), "zx": (0, 2),
}


TENSOR_LABELS = {
    "stress": (r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"),
    "stress_dev": (
        r"$\sigma^{\mathrm{dev}}_1$",
        r"$\sigma^{\mathrm{dev}}_2$",
        r"$\sigma^{\mathrm{dev}}_3$",
    ),
    "strain": (r"$\epsilon_1$", r"$\epsilon_2$", r"$\epsilon_3$"),
    "strain_rate": (
        r"$\dot{\epsilon}_1$",
        r"$\dot{\epsilon}_2$",
        r"$\dot{\epsilon}_3$",
    ),
    "strain_plastic": (r"$\epsilon^p_1$", r"$\epsilon^p_2$", r"$\epsilon^p_3$"),
    "strain_elastic": (r"$\epsilon^e_1$", r"$\epsilon^e_2$", r"$\epsilon^e_3$"),
}

TENSOR_SYMBOL = {
    "stress": r"$\sigma$",
    "stress_dev": r"$\sigma^{\mathrm{dev}}$",
    "strain": r"$\epsilon$",
    "strain_rate": r"$\dot{\epsilon}$",
    "strain_plastic": r"$\epsilon^p$",
    "strain_elastic": r"$\epsilon^e$",
}

def unpack_voigt6(tensor_voight):
    """
    Unpack (N, 6) Voigt-ordered array into (N, 3, 3) symmetric tensors.

    Voigt ordering: [xx, yy, zz, xy, yz, zx].

    Parameters
    ----------
    tensor_voight : array-like, shape (N, 6)

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
    """
    tensor_voight = np.asarray(tensor_voight, dtype=float)
    n = tensor_voight.shape[0]
    t = np.zeros((n, 3, 3))
    for col, (i, j) in enumerate(_VOIGT_MAP):
        t[:, i, j] = tensor_voight[:, col]
        t[:, j, i] = tensor_voight[:, col]
    return t


def unpack_components(arrays):
    """
    Assemble (N, 3, 3) symmetric tensors from a dict of component arrays.

    Parameters
    ----------
    arrays : dict[str, array-like]
        Maps component labels (xx, yy, zz, xy, yz, zx) to (N,) arrays.

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
    """
    first = next(iter(arrays.values()))
    n = len(np.asarray(first))
    t = np.zeros((n, 3, 3))
    for comp, arr in arrays.items():
        i, j = _COMP_IDX[comp]
        arr = np.asarray(arr, dtype=float)
        t[:, i, j] = arr
        t[:, j, i] = arr
    return t


def eigenvalues(tensors):
    """
    Eigenvalues of an array of symmetric 3x3 tensors, sorted ascending.

    Parameters
    ----------
    tensors : array-like, shape (N, 3, 3)

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Eigenvalues per cell, column 0 smallest (most compressive).
    """
    return np.linalg.eigvalsh(np.asarray(tensors, dtype=float))


def eigenvectors(tensors):
    """
    Eigenvectors of an array of symmetric 3x3 tensors.

    Parameters
    ----------
    tensors : array-like, shape (N, 3, 3)

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
        Eigenvectors as columns, sorted by ascending eigenvalue.
    """
    _, vecs = np.linalg.eigh(np.asarray(tensors, dtype=float))
    return vecs


def rot_tensor(tensor, angle, axis):
    """
    Rotate a 2nd-order tensor by a given axis and angle.

    Parameters
    ----------
    tensor : array-like, shape (3, 3)
        Tensor to rotate.
    angle : float
        Rotation angle in degrees.
    axis : int
        Axis index: 0=x(E), 1=y(N), 2=z(U).

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Rotated tensor.

    """
    T = np.asarray(tensor, dtype=float)
    if T.shape != (3, 3):
        raise ValueError("tensor must be shape (3, 3).")

    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)

    if axis == 2:
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    elif axis == 1:
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    elif axis == 0:
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    else:
        raise ValueError("axis must be one of {0, 1, 2}.")

    return R @ T @ R.T


def validate_normals(normals):
    """
    Validate and normalize ENU normal vectors.

    Parameters
    ----------
    normals : array-like, shape (3,) or (N, 3)
        Normal vector(s) in ENU coordinates.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Unit normal vector(s), always 2-D.

    """
    normals = np.asarray(normals, dtype=float)
    if normals.ndim == 1:
        if normals.shape != (3,):
            raise ValueError("normal must be length-3.")
        n = normals[None, :]
    elif normals.ndim == 2:
        if normals.shape[1] != 3:
            raise ValueError("normals must have shape (N, 3).")
        n = normals
    else:
        raise ValueError("normals must be shape (3,) or (N,3).")

    nn = np.linalg.norm(n, axis=1)
    if np.any(nn == 0):
        raise ValueError("normal vectors must be non-zero.")
    return n / nn[:, None]


def reconstruct_from_principals(values, directions):
    """
    Build symmetric tensors from principal values and directions.

    Computes the dyad sum :math:`\\sum_i v_i (d_i \\otimes d_i)` per cell.

    Parameters
    ----------
    values : array-like, shape (N, 3)
        Principal values per cell, columns ordered to match directions.
    directions : array-like, shape (N, 3, 3)
        Principal directions stored as columns: ``directions[:, :, i]``
        is the i-th eigenvector.

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
    """
    values = np.asarray(values, dtype=float)
    directions = np.asarray(directions, dtype=float)
    return np.einsum("ni,nji,nki->njk", values, directions, directions)


def resolved_shear_enu(sigma, plane=None, normal=None, eps=1e-12):
    """
    Resolve shear traction of a stress tensor on a plane (ENU).

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates.
    plane : array-like, shape (2,), optional
        [strike, dip] in degrees (right-hand rule).
    normal : array-like, shape (3,), optional
        Plane unit normal in ENU coordinates [E, N, U].
    eps : float
        Threshold for treating shear magnitude as zero.

    Returns
    -------
    tau : float
        Shear traction magnitude (always non-negative).
    tau_hat : numpy.ndarray, shape (3,)
        Directed unit shear traction vector in ENU. Vector carries kinematic sense.

    Notes
    -----
    ``tau_hat`` is the direction in which material on the
    positive-normal side of the plane is pushed by shear stress.
    """

    S = np.asarray(sigma, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("sigma must be shape (3, 3).")

    if (plane is None) == (normal is None):
        raise ValueError("Provide exactly one of plane or normal.")

    if normal is None:
        plane = np.asarray(plane, dtype=float)
        n = tr.plane_sphe2enu(plane[0], plane[1])
    else:
        n = validate_normals(normal)[0]

    t = S @ n
    t_n = np.dot(t, n) * n
    t_s = t - t_n

    mag = float(np.linalg.norm(t_s))
    if mag < eps:
        return 0.0, np.zeros(3, dtype=float)

    return mag, t_s / mag


def resolved_rake(T, strikes, dips, eps=1e-12):
    """
    Predicted slip rake from the resolved shear component of a tensor on
    each fault.

    For each plane, resolves the in-plane shear component of the tensor
    and converts it to a signed rake (Aki & Richards). Faults where the
    shear magnitude is below ``eps`` get NaN.

    Parameters
    ----------
    T : array-like, shape (3, 3)
        Symmetric tensor in ENU coordinates (stress, strain, strain rate,
        ...).
    strikes : array-like, shape (N,)
        Strike angles in degrees.
    dips : array-like, shape (N,)
        Dip angles in degrees.
    eps : float
        Threshold below which the shear component is treated as zero.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Predicted signed rake in degrees. NaN where the in-plane shear
        component is negligible.
    """
    S = np.asarray(T, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("T must be shape (3, 3).")

    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    dips = np.atleast_1d(np.asarray(dips, dtype=float))

    # plane normals, shape (N, 3)
    n = np.atleast_2d(tr.plane_sphe2enu(strikes, dips))

    # traction, normal component, shear component
    t = n @ S.T
    t_n = np.einsum("ij,ij->i", t, n)[:, None] * n
    t_s = t - t_n
    mag = np.linalg.norm(t_s, axis=1)

    # normalize shear vectors
    safe = mag > eps
    t_s[safe] /= mag[safe, None]

    # project onto plane basis to get rake
    out = np.full(len(strikes), np.nan)
    if np.any(safe):
        out[safe] = tr.slip_enu2rake(t_s[safe], strikes[safe], dips[safe])

    return out


def axes_misfit(vecs_a, vecs_b):
    """
    Angular misfit between two sets of principal axes.

    Parameters
    ----------
    vecs_a : array-like, shape (3, 3)
        Eigenvectors as columns (e.g. from Kostrov tensor).
    vecs_b : array-like, shape (3, 3)
        Eigenvectors as columns (e.g. from model tensor).

    Returns
    -------
    angles : numpy.ndarray, shape (3,)
        Misfit angle in degrees for each matched pair.
    pairs : list of (int, int)
        Index pairs (i_a, i_b) giving the matching.
    """
    vecs_a = np.asarray(vecs_a, dtype=float)
    vecs_b = np.asarray(vecs_b, dtype=float)
    dots = np.abs(vecs_a.T @ vecs_b)

    angles = np.zeros(3)
    pairs = []
    used = set()
    for i in range(3):
        for j in np.argsort(-dots[i]):
            if j not in used:
                used.add(j)
                angles[i] = np.rad2deg(np.arccos(np.clip(dots[i, j], 0, 1)))
                pairs.append((i, j))
                break

    return angles, pairs


def plane_stress(sigma, strikes, dips, pf=0.0):
    """
    Effective normal stress and shear stress magnitude on planes.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes, dips : float or array-like
        Plane orientations in degrees (right-hand rule).
    pf : float
        Pore fluid pressure, positive, in the units of ``sigma``.

    Returns
    -------
    sn : numpy.ndarray, shape (N,)
        Effective normal stress, compression positive.
    tau : numpy.ndarray, shape (N,)
        Shear stress magnitude.
    """
    S = np.asarray(sigma, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("sigma must be shape (3, 3).")
    n = np.atleast_2d(tr.plane_sphe2enu(strikes, dips))
    t = n @ S.T
    sn = np.einsum("ij,ij->i", t, n)
    tau = np.linalg.norm(t - sn[:, None] * n, axis=1)
    return -sn - pf, tau


def principal_effective(sigma, pf=0.0):
    """
    Effective principal stresses, compression positive, sorted descending.

    Returns ``(s1, s2, s3)`` with ``s1`` the most compressive.
    """
    return -np.linalg.eigvalsh(np.asarray(sigma, dtype=float)) - pf


def mohr_ts_max(sigma, pf=0.0, eps=1e-12):
    """
    Maximum slip tendency over all plane orientations.

    The maximum of :math:`\\tau / \\sigma_n'` lies on the outer Mohr circle, at the
    tangent from the origin:

    .. math::

       T_{s,max} = \\frac{\\sigma_1' - \\sigma_3'}{2\\sqrt{\\sigma_1' \\sigma_3'}}

    with effective principal stresses taken compression positive.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    pf : float
        Pore fluid pressure, positive.
    eps : float
        Threshold for an isotropic stress or a zero least compressive stress.

    Returns
    -------
    float
        0 for an isotropic stress, ``inf`` if the least compressive effective
        stress is not compressive.
    """
    s1, _, s3 = principal_effective(sigma, pf)
    if s1 - s3 < eps:
        return 0.0
    if s3 < eps:
        return np.inf
    return float((s1 - s3) / (2.0 * np.sqrt(s1 * s3)))


def slip_tendency(sigma, strikes, dips, pf=0.0, normalize=False, eps=1e-12):
    """
    Slip tendency :math:`T_s = \\tau / \\sigma_n'` for one or many planes.

    Ratio of the resolved shear stress to the effective normal stress
    :math:`\\sigma_n' = \\sigma_n - p_f`, compression positive (Morris et al., 1996;
    Moeck et al., 2009). It is compared with the friction coefficient: planes with
    :math:`T_s \\geq \\mu` are critically stressed. Planes with non-compressive
    effective normal stress get ``inf``.

    With ``normalize=True`` the result is :math:`T_s / T_{s,max}`, as plotted by
    Morris et al. (1996). It ranks orientations within one stress state and is not
    comparable between stress states. It is 0 for an isotropic stress and NaN when
    the least compressive effective stress is not compressive.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes : float or array-like
        Strike angle(s) in degrees.
    dips : float or array-like
        Dip angle(s) in degrees.
    pf : float
        Pore fluid pressure, positive, in the units of ``sigma``.
    normalize : bool
        Divide by :func:`mohr_ts_max`.
    eps : float
        Threshold for near-zero stresses.

    Returns
    -------
    numpy.ndarray or float
        Slip tendency. Scalar if input is scalar.

    References
    ----------
    Morris, A., Ferrill, D. A., & Henderson, D. B. (1996). Slip-tendency
    analysis and fault reactivation. *Geology*, 24(3), 275-278.

    Moeck, I., Kwiatek, G., & Zimmermann, G. (2009). Slip tendency analysis, fault
    reactivation potential and induced seismicity in a deep geothermal reservoir.
    *J. Struct. Geol.*, 31(10), 1174-1182.
    """
    scalar = np.ndim(strikes) == 0 and np.ndim(dips) == 0
    sn, tau = plane_stress(sigma, strikes, dips, pf)

    out = np.full(sn.shape, np.inf)
    ok = sn > eps
    out[ok] = tau[ok] / sn[ok]

    if normalize:
        ts_max = mohr_ts_max(sigma, pf, eps)
        if ts_max == 0.0:
            out = np.zeros(sn.shape)
        elif ts_max == np.inf:
            out = np.full(sn.shape, np.nan)
        else:
            out = np.clip(out / ts_max, 0.0, 1.0)
    return float(out[0]) if scalar else out


def dilation_tendency(sigma, strikes, dips, eps=1e-12):
    """
    Dilation tendency :math:`T_d = (\\sigma_1 - \\sigma_n) / (\\sigma_1 - \\sigma_3)`.

    With :math:`\\sigma_1` the most compressive principal stress. The ratio is the
    same in either sign convention and does not depend on pore pressure. Range
    [0, 1], NaN for an isotropic stress.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes : float or array-like
        Strike angle(s) in degrees.
    dips : float or array-like
        Dip angle(s) in degrees.
    eps : float
        Threshold for an isotropic stress.

    Returns
    -------
    numpy.ndarray or float
        Dilation tendency. Scalar if input is scalar.
    """
    scalar = np.ndim(strikes) == 0 and np.ndim(dips) == 0
    sn, _ = plane_stress(sigma, strikes, dips)
    s1, _, s3 = principal_effective(sigma)

    out = np.full(sn.shape, np.nan)
    if s1 - s3 >= eps:
        out = np.clip((s1 - sn) / (s1 - s3), 0.0, 1.0)
    return float(out[0]) if scalar else out


def summarized_tendency(sigma, strikes, dips, pf=0.0, eps=1e-12):
    """
    Summarized slip and dilation tendency :math:`T_{SD} = T_s + T_d`.

    Sum of the raw :func:`slip_tendency` and :func:`dilation_tendency`, as defined
    by Jolie et al. (2016). It inherits the divergence of :math:`T_s` as the
    effective normal stress approaches zero, and is ``inf`` on planes with
    non-compressive effective normal stress.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes : float or array-like
        Strike angle(s) in degrees.
    dips : float or array-like
        Dip angle(s) in degrees.
    pf : float
        Pore fluid pressure, positive, in the units of ``sigma``.
    eps : float
        Threshold for near-zero stresses.

    Returns
    -------
    numpy.ndarray or float
        Summarized tendency. Scalar if input is scalar.

    References
    ----------
    Jolie, E., Klinkmueller, M., Moeck, I., & Bruhn, D. (2016). Linking gas fluxes
    at Earth's surface with fracture zones in an active geothermal field.
    *Geology*, 44(3), 187-190.
    """
    ts = slip_tendency(sigma, strikes, dips, pf=pf, eps=eps)
    td = dilation_tendency(sigma, strikes, dips, eps=eps)
    out = np.asarray(ts) + np.asarray(td)
    return float(out) if out.ndim == 0 else out


def pressure_to_slip(sigma, strikes, dips, pf=0.0, friction=0.6):
    """
    Pore pressure increase needed for Coulomb slip, :math:`\\sigma_n' - \\tau / \\mu`.

    For a cohesionless plane, slip occurs when :math:`\\tau \\geq \\mu \\sigma_n'`.
    The returned value is the additional pore pressure that brings the plane to
    that condition, in the units of ``sigma``. Negative values mark planes already
    beyond frictional failure.

    Parameters
    ----------
    sigma : array-like, shape (3, 3)
        Stress tensor in ENU coordinates, compression negative.
    strikes : float or array-like
        Strike angle(s) in degrees.
    dips : float or array-like
        Dip angle(s) in degrees.
    pf : float
        Pore fluid pressure, positive, in the units of ``sigma``.
    friction : float
        Friction coefficient :math:`\\mu`.

    Returns
    -------
    numpy.ndarray or float
        Pressure to slip. Scalar if input is scalar.
    """
    scalar = np.ndim(strikes) == 0 and np.ndim(dips) == 0
    sn, tau = plane_stress(sigma, strikes, dips, pf)
    out = sn - tau / friction
    return float(out[0]) if scalar else out


def kostrov_tensor(strikes, dips, rakes):
    """
    Kostrov (1974) summed moment tensor from a fault population.

    Each fault contributes a symmetric dyad 1/2(s*n + n*s) where s
    is the unit slip vector (from signed rake) and n is the fault
    normal. The sum gives a tensor whose eigenvectors are the bulk
    kinematic axes (shortening, intermediate, extension).

    All faults are weighted equally (unit potency).

    Parameters
    ----------
    strikes : array-like, shape (N,)
        Strike in degrees (right-hand rule).
    dips : array-like, shape (N,)
        Dip in degrees.
    rakes : array-like, shape (N,)
        Signed rake in degrees (Aki & Richards, (-180, 180]).

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        Symmetric Kostrov tensor in ENU coordinates.
    """
    strikes = np.asarray(strikes, dtype=float)
    dips = np.asarray(dips, dtype=float)
    rakes = np.asarray(rakes, dtype=float)

    # slip vectors: directed ENU, shape (N, 3)
    slips = tr.slip_rake2enu(strikes, dips, rakes)
    if slips.ndim == 1:
        slips = slips[None, :]

    # fault normals: ENU, shape (N, 3)
    normals = tr.plane_sphe2enu(strikes, dips)
    if normals.ndim == 1:
        normals = normals[None, :]

    # Kostrov sum: 1/2 * sum(s*n + n*s)
    K = np.einsum("ki,kj->ij", slips, normals) + np.einsum("ki,kj->ij", normals, slips)
    K *= 0.5

    return K


def pbt_axes(strikes, dips, rakes):
    """
    P, T and B axes of double-couple mechanisms in ENU.

    With the hanging-wall normal ``n`` and the slip ``s`` of one nodal plane,
    :math:`P = (n - s)/\\sqrt{2}`, :math:`T = (n + s)/\\sqrt{2}` and
    :math:`B = n \\times s`.
    T is the extension axis of the dyad used in :func:`kostrov_tensor`.

    Parameters
    ----------
    strikes, dips, rakes : array-like, shape (N,)
        Nodal plane in degrees (right-hand rule, Aki & Richards rake).

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
        Axes as columns: ``[:, :, 0]`` P, ``[:, :, 1]`` B, ``[:, :, 2]`` T, the same
        order as the eigenvectors of a Kostrov or stress tensor.
    """
    s = np.atleast_2d(tr.slip_rake2enu(strikes, dips, rakes))
    n = np.atleast_2d(tr.plane_sphe2enu(strikes, dips))
    p, t = (n - s) / np.sqrt(2), (n + s) / np.sqrt(2)
    return np.stack([p, np.cross(n, s), t], axis=-1)


def pbt_plunges(axes):
    """
    Plunges in degrees of P, T and B axes.

    Parameters
    ----------
    axes : array-like, shape (N, 3, 3) or (3, 3)
        Axes as columns in the order P, B, T, as returned by :func:`pbt_axes` or by
        the eigenvectors of a tensor in ascending order.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Plunges of P, T and B, in that order.
    """
    a = np.asarray(axes, dtype=float)
    if a.ndim == 2:
        a = a[None]
    pl = np.degrees(np.arcsin(np.clip(np.abs(a[:, 2, :]), 0.0, 1.0)))
    return pl[:, [0, 2, 1]]


FMC_CLASSES = ("N", "N-SS", "SS-N", "SS", "SS-R", "R-SS", "R")


def fmc_class(plunges, pure=67.5):
    """
    Mechanism class from the (P, T, B) plunges.

    A pure class (N, SS, R) where the largest plunge is ``pure`` degrees or more.
    Otherwise the class is named by the largest plunge and then the larger of the
    other two, except that P and T next to each other stay normal or reverse. These
    are the seven regions drawn by :func:`fem2geo.plots.ternary_frame`, after the FMC
    diagram of Alvarez-Gomez (2019).

    Parameters
    ----------
    plunges : array-like, shape (N, 3)
        Plunges of P, T and B in degrees.
    pure : float
        Plunge in degrees above which a mechanism is of a pure class.

    Returns
    -------
    numpy.ndarray of str, shape (N,)
    """
    pl = np.atleast_2d(np.asarray(plunges, dtype=float))
    order = np.argsort(-pl, axis=1)
    big, second = order[:, 0], order[:, 1]
    name = {
        (0, 1): "N", (0, 2): "N-SS", (2, 0): "SS-N", (2, 1): "SS-R",
        (1, 2): "R-SS", (1, 0): "R",
    }
    out = np.array([name[(i, j)] for i, j in zip(big, second)], dtype=object)
    top = pl.max(axis=1) >= pure
    out[top] = np.array(["N", "R", "SS"], dtype=object)[big[top]]
    return out
