from math import pi, cos, sin
from pathlib import Path
import json
import sys
import tempfile
import unittest

from nbody_uldm import (
    ConcentricGeometry, PlaneWave, Problem, Sphere, solve, solve_concentric, solve_four_layer,
)


class InterfaceTests(unittest.TestCase):
    def test_four_layer_inputs_before_worker_start(self):
        options = dict(k=1., d=1e21, checkout=".", work_dir="unused")
        with self.assertRaisesRegex(ValueError, "sensor"):
            solve_four_layer("both", **options)
        with self.assertRaisesRegex(ValueError, "precision"):
            solve_four_layer("SUEP", precision_digits=15, **options)
        with self.assertRaisesRegex(ValueError, "fresh"):
            solve_four_layer("SUREF", **options)

    def test_invalid_geometry(self):
        a = Sphere((0, 0, 0), 1., 4.)
        b = Sphere((0, 0, 2), 1., 4.)
        with self.assertRaisesRegex(ValueError, "touching"):
            Problem((a, b), .2, (PlaneWave((0, 0, 1)),))

    def test_normalizes_incidence(self):
        self.assertEqual(PlaneWave((3, 0, 4)).direction, (.6, 0., .8))
        with self.assertRaisesRegex(ValueError, "direction"):
            PlaneWave((0, 0, 0))

    def test_concentric_geometry_validation(self):
        geometry = ConcentricGeometry(1., 1.5, 2., 4., 5.)
        self.assertEqual(geometry.shell_outer_radius, 2.)
        with self.assertRaisesRegex(ValueError, "0 < core"):
            ConcentricGeometry(1., 1., 2., 4., 5.)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            ConcentricGeometry(1., 1.5, 2., -1., 5.)


class AdapterTests(unittest.TestCase):
    """Exercise process plumbing with fake legacy modules, not the physics."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.legacy = self.root / "screening/code/exploratory/multipole_finite_k_forces_20261013_v2"
        self.legacy.mkdir(parents=True)
        self.study = self.root / "n-body/code/exploratory/concentric_spheres_20261123_v1"
        self.study.mkdir(parents=True)
        self.outputs = self.root / "screening/outputs"
        self.outputs.mkdir()
        self.problem = Problem((Sphere((0,0,-1.5), 1, 4), Sphere((0,0,1.5), 1,4)), .2,
                               (PlaneWave((0,0,1)), PlaneWave((cos(pi/3), sin(pi/3), 0))))
        self.options = dict(checkout=self.root, python=sys.executable)

    def write(self, name, text):
        (self.legacy / (name + ".py")).write_text(text)

    def test_analytic_worker_and_projection(self):
        self.write("transport", "def transport(k,V,R):\n assert (k,V,R)==(.2,4,1)\n return {'force': 2}\n")
        one = Problem(self.problem.spheres[:1], .2, self.problem.waves[:1])
        actual = solve(one, "analytic_sphere", **self.options)
        self.assertEqual(actual.forces, (((0.,0.,2.),),))

    def test_global_dest_and_origin_validation(self):
        with self.assertRaisesRegex(ValueError, "fresh work_dir"):
            solve(self.problem, "global_multipole", **self.options,
                  work_dir=self.root/"outside", inner_radius=.4)
        with self.assertRaisesRegex(ValueError, "vacuum core"):
            solve(self.problem, "global_multipole", **self.options,
                  work_dir=self.outputs/"new", inner_radius=.5)

    def test_local_rotation_and_shapes(self):
        legacy = self.legacy.parent / "few_spheres_wave_20261013_v1"
        legacy.mkdir()
        (legacy/"spheres.py").write_text("""
import numpy as np
class P:
 def solve(self, ds):
  assert ds == [1., 0.]
  return self
 def forces(self, order):
  return np.array([[[0.,2.],[0.,0.],[3.,4.]],[[0.,6.],[0.,0.],[7.,8.]]])
def prepare(z,k,s,L,order):
 assert (z,k,s,L,order)==([-1.5,1.5],.2,2.,16,96)
 return P()
""")
        r = solve(self.problem, "local_spheres", **self.options).forces
        self.assertEqual(r[0][0], (0.,0.,3.))
        self.assertAlmostEqual(r[0][1][0], 1.)
        self.assertAlmostEqual(r[0][1][1], 3**.5)
        self.assertEqual(r[1][1][2], 8.)

    def test_global_guard_and_shapes(self):
        self.write("resources", """
class Run:
 def __init__(self, path): self.output=path
 def __enter__(self): self.output.mkdir(); return self
 def __exit__(self,*exc):
  (self.output/'guard-exit').write_text('ok')
  print('guard receipt')
""")
        self.write("materials", """
class Sphere:
 def __init__(self, *a): assert len(a)==3
class SpheresMaterial:
 def __init__(self,L,bodies,p):
  assert L==14 and len(bodies)==2 and p.parent.is_dir()
  self.indices=[]; self.support_radius_m=2.5
""")
        self.write("radial_v2", """
def solve_radial(*a,**k):
 assert k['inner_radius_m']==.4 and k['outer_radius_m']==2.8
 assert k['incident_coefficients'].shape==(1,2)
""")
        self.write("incident", "import numpy as np\ndef plane_wave(*a,**k): return np.ones((1,1))")
        self.write("forces", "import numpy as np\ndef surface_force(s,m,i,n): return np.full((3,2), float(i))")
        out = self.outputs/"new"
        r = solve(self.problem,"global_multipole",**self.options,work_dir=out,inner_radius=.4)
        self.assertEqual(r.forces[1][0], (1.,1.,1.))
        self.assertTrue((out/"guard-exit").is_file())

    def test_concentric_worker_and_named_force_partition(self):
        self.write("resources", """
class Run:
 def __init__(self, path): self.output=path
 def __enter__(self): self.output.mkdir(); return self
 def __exit__(self,*exc):
  (self.output/'guard-exit').write_text('ok')
""")
        (self.study / "full_solver.py").write_text("""
def run_case(p):
 assert p['radii']==[1.0,1.5,2.0] and p['potentials']==[4.0,5.0]
 assert p['contours']==[1.25,1.4,2.2,2.4] and p['mu']==[-1.0,0.0,1.0]
 return {'contour_forces': [[0,0,2],[0,0,2],[0,0,7],[0,0,7]],
         'material_forces': [[0,0,2],[0,0,5]], 'tensor': []}
""")
        (self.study / "born.py").write_text("""
def born_case(p):
 return {'body_coefficients': [[0,0,3],[0,0,4]], 'tensor1': []}
""")
        geometry = ConcentricGeometry(1., 1.5, 2., 4., 5.)
        out = self.outputs / "concentric"
        result = solve_concentric(
            geometry, k=.2, coupling=.01,
            contours=(1.25, 1.4, 2.2, 2.4), mu=(-1, 0, 1),
            checkout=self.root, work_dir=out, python=sys.executable,
        )
        self.assertEqual(result["forces"]["core"], [0, 0, 2])
        self.assertEqual(result["forces"]["shell"], [0, 0, 5])
        self.assertEqual(result["forces"]["total"], [0, 0, 7])
        self.assertEqual(result["born"]["body_coefficients"][1], [0, 0, 4])
        self.assertEqual(result["sampling_basis"]["tensor_components"], "Cartesian xyz")
        self.assertTrue(result["study_sources_unchanged"])
        self.assertTrue((out / "result.json").is_file())
        persisted = json.loads((out / "result.json").read_text())
        self.assertEqual(persisted["forces"], result["forces"])
        self.assertEqual(persisted["sampling_basis"], result["sampling_basis"])
        self.assertTrue((out / "guard-exit").is_file())

    def test_concentric_requires_gap_and_exterior_contours(self):
        geometry = ConcentricGeometry(1., 1.5, 2., 4., 5.)
        with self.assertRaisesRegex(ValueError, "gap radius"):
            solve_concentric(
                geometry, k=.2, coupling=.01, contours=(2.2,), mu=(0,),
                checkout=self.root, work_dir=self.outputs/"unused", python=sys.executable,
            )
        with self.assertRaisesRegex(ValueError, "every contour"):
            solve_concentric(
                geometry, k=.2, coupling=.01, contours=(1.25, 1.75, 2.2), mu=(0,),
                checkout=self.root, work_dir=self.outputs/"unused", python=sys.executable,
            )

    def test_concentric_rejects_born_undersampled_angular_rules(self):
        geometry = ConcentricGeometry(1., 1.5, 2., 4., 5.)
        for angular_order in range(4, 8):
            with self.subTest(angular_order=angular_order):
                with self.assertRaisesRegex(ValueError, "angular_order.*>= 8"):
                    solve_concentric(
                        geometry, k=.2, coupling=.01, contours=(1.25, 2.2), mu=(0,),
                        angular_order=angular_order, checkout=self.root,
                        work_dir=self.outputs/"unused", python=sys.executable,
                    )


if __name__ == "__main__":
    unittest.main()
