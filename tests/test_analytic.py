"""
End-to-end checks against an analytic stress field: the synthetic strike-slip
model of tutorial 10 (sigma_1 horizontal at N30E, sigma_2 vertical), read through
the user schema of that tutorial.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fem2geo.internal.schema import ModelSchema
from fem2geo.model import Model
from fem2geo.utils import tensor as tm
from fem2geo.utils import transform as tr

TUT = Path(__file__).parent.parent / "tutorials" / "10_custom_schema"
spec = importlib.util.spec_from_file_location("make_model", TUT / "make_model.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)

DEPTH = 5000.0
PF = 1000.0 * 9.81 * DEPTH


def analytic():
    """Effective principal stresses (compression positive) at the site depth."""
    sv = mm.RHO * mm.G * DEPTH
    return mm.KH * sv - PF, sv - PF, mm.KHMIN * sv - PF


def on_vertical_plane(strike):
    """Analytic sn' and tau on a vertical plane, from its angle to sigma_1."""
    s1, _, s3 = analytic()
    b = np.radians(strike + 90.0 - mm.AZ)
    return s1 * np.cos(b) ** 2 + s3 * np.sin(b) ** 2, (s1 - s3) * abs(
        np.sin(b) * np.cos(b)
    )


class TestSyntheticStrikeSlip(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "model.vtu"
        mm.build(str(path))
        schema = ModelSchema.load(TUT / "toy_solver.yaml")
        site = Model.from_file(path, schema).extract([0, 0, -DEPTH], 1500)
        cls.S = site.avg_tensor("stress")
        cls.vals, cls.vecs = site.avg_principals("stress")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_principal_values(self):
        s1, s2, s3 = analytic()
        np.testing.assert_allclose(-self.vals - PF, [s1, s2, s3], rtol=1e-9)

    def test_principal_directions(self):
        p, a = tr.line_enu2sphe(self.vecs[:, 0])
        self.assertAlmostEqual(p, 0.0, places=6)
        self.assertAlmostEqual(a % 180.0, mm.AZ, places=6)
        p, _ = tr.line_enu2sphe(self.vecs[:, 1])
        self.assertAlmostEqual(p, 90.0, places=6)

    def test_slip_and_dilation_tendency(self):
        s1, _, s3 = analytic()
        for strike in (0.0, 60.0, 30.0, 120.0, 75.0):
            sn, tau = on_vertical_plane(strike)
            ts = tm.slip_tendency(self.S, strike, 90.0, pf=PF)
            td = tm.dilation_tendency(self.S, strike, 90.0)
            self.assertAlmostEqual(ts, tau / sn, places=9)
            self.assertAlmostEqual(td, (s1 - sn) / (s1 - s3), places=9)

    def test_optimal_plane_reaches_ts_max(self):
        s1, _, s3 = analytic()
        ts_max = (s1 - s3) / (2 * np.sqrt(s1 * s3))
        self.assertAlmostEqual(tm.mohr_ts_max(self.S, pf=PF), ts_max, places=9)
        beta = 0.5 * np.arctan(1.0 / ts_max)
        strike = mm.AZ - 90.0 + np.degrees(np.pi / 2 - beta)
        ts = tm.slip_tendency(self.S, strike, 90.0, pf=PF, normalize=True)
        self.assertAlmostEqual(ts, 1.0, places=6)

    def test_pressure_to_slip(self):
        for strike in (0.0, 60.0):
            sn, tau = on_vertical_plane(strike)
            dp = tm.pressure_to_slip(self.S, strike, 90.0, pf=PF, friction=0.6)
            self.assertAlmostEqual(dp, sn - tau / 0.6, delta=1e-6 * sn)

    def test_wallace_bott_conjugate_set(self):
        rakes = tm.resolved_rake(self.S, [0.0, 180.0, 60.0, 240.0], [90.0] * 4)
        np.testing.assert_allclose(np.cos(np.radians(rakes)), [-1, -1, 1, 1], atol=1e-9)

    def test_kostrov_of_conjugate_set(self):
        K = tm.kostrov_tensor([0.0, 60.0], [90.0, 90.0], [180.0, 0.0])
        angles, pairs = tm.axes_misfit(np.linalg.eigh(K)[1], self.vecs)
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 2)])
        np.testing.assert_allclose(angles, 0.0, atol=1e-6)
