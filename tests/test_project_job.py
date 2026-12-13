import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyvista as pv

from fem2geo.jobs import project

DATA = Path(__file__).parent.parent / "tutorials" / "data"


def config(dst, out):
    return {
        "job": "project",
        "data": {"raster": {"file": str(DATA / "topo_chile.tif"), "z_band": 1}},
        "src": {
            "crs": "epsg:4326", "xy_units": "deg", "z_units": "m", "z_positive": "up",
            "bbox": {"lon": [-71.0, -70.0], "lat": [-20.5, -19.5]},
        },
        "dst": dst,
        "output": {"dir": str(out), "file": "topo.vtp"},
    }


class TestProjectNoAnchor(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_utm_output(self):
        project.run(config({"units": "m", "crs": "epsg:32719"}, self.tmp), self.tmp)
        pts = pv.read(str(self.tmp / "topo.vtp")).points
        self.assertTrue(np.all((pts[:, 0] > 2e5) & (pts[:, 0] < 5e5)))
        self.assertTrue(np.all((pts[:, 1] > 7.7e6) & (pts[:, 1] < 7.9e6)))

    def test_requires_crs_or_anchor(self):
        with self.assertRaises(ValueError):
            project.run(config({"units": "m"}, self.tmp), self.tmp)

    def test_rejects_geographic_dst(self):
        with self.assertRaises(ValueError):
            project.run(config({"units": "m", "crs": "epsg:4326"}, self.tmp), self.tmp)
