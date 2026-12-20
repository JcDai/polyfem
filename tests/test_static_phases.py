"""Exercise the installed CLI with a static constrained Bernstein problem."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import h5py
import numpy as np


BINARY = Path(os.environ.get("POLYFEM_BIN", Path(__file__).resolve().parents[1] / "build/PolyFEM_bin")).resolve()


@unittest.skipUnless(BINARY.is_file(), "Set POLYFEM_BIN to the built executable")
class StaticPhases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.inputs / "mesh.msh").write_text("""$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 0.25 0.25 0.25
$EndNodes
$Elements
4
1 4 2 1 1 1 2 3 5
2 4 2 1 1 1 2 5 4
3 4 2 1 1 1 5 3 4
4 4 2 1 1 5 2 3 4
$EndElements
""")
        with h5py.File(self.inputs / "hard.h5", "w") as f:
            f["A"] = np.eye(4, 5)
            f["b"] = np.tile([0.001, 0., 0.], (4, 1))
        with h5py.File(self.inputs / "fit.h5", "w") as f:
            f["A"] = np.eye(5)[4:]
            f["b"] = [[0.015, 0., 0.]]
        self.case = {
            "geometry": [{"mesh": "mesh.msh", "volume_selection": 1}],
            "space": {"discr_order": 1, "basis_type": "Bernstein"},
            "materials": [{"id": 1, "type": "JensenAMIPS"}],
            "constraints": {"hard": ["hard.h5"], "soft": self.soft(100)},
            "solver": {"advanced": {"check_inversion": "Discrete"},
                       "nonlinear": {"solver": "Newton", "grad_norm_tol": 1e-8}},
            "experiments": {"al_soft_scale": 0},
            "output": {"json": "stats.json", "checkpoint": {"path": "state.h5"}},
        }

    @staticmethod
    def soft(weight):
        return [{"name": "fitting", "data": "fit.h5", "weight": weight}]

    def solve(self, name, config, success=True):
        out = self.root / name
        out.mkdir()
        path = out / "run.json"
        path.write_text(json.dumps(config))
        result = subprocess.run([BINARY, "-j", path, "-o", out, "--max_threads", "1"],
                                env={**os.environ, "NANOMPI_NUM_RANKS": "1"}, cwd=out,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        if not success:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((out / "state.h5").exists())
            return result.stdout
        self.assertEqual(result.returncode, 0, result.stdout[-1200:])
        info = json.loads((out / "stats.json").read_text())["solver_info"][-1]["info"]
        with h5py.File(out / "state.h5") as f:
            self.assertEqual(f["checkpoint/metadata/dt"][()], 0)
            return f["checkpoint/state/solution"][:], info

    def test_limit_does_not_publish_a_checkpoint(self):
        self.case["root_path"] = str(self.inputs)
        self.case["solver"]["solve_phase"] = "reduced"
        self.case["solver"]["nonlinear"].update(max_iterations=1, allow_out_of_iterations=True)
        self.assertIn("Reduced solve did not converge", self.solve("limit", self.case, success=False))

    def test_conservative_amips_quadrature(self):
        self.case["root_path"] = str(self.inputs)
        self.case["materials"][0].update(type="AMIPS", power=1, use_rest_pose=True)
        self.case["solver"].update(solve_phase="project", advanced={"check_inversion": "ConservativeStatic"})
        self.solve("a", self.case)
        self.solve("b", {"input": {"checkpoint": {"path": "../a/state.h5"}},
                         "solver": {"solve_phase": "reduced"}})
        with h5py.File(self.root / "a/state.h5") as a, h5py.File(self.root / "b/state.h5") as b:
            for key in ("checkpoint/state/quadrature_sizes", "checkpoint/state/quadrature"):
                np.testing.assert_array_equal(a[key][:], b[key][:])

    def test_projection_and_restarts(self):
        self.case["root_path"] = str(self.inputs)
        baseline, _ = self.solve("full", self.case)
        self.case["solver"]["solve_phase"] = "project"
        projected, info = self.solve("a", self.case)
        self.assertEqual(info["reduced_iterations"], 0)
        self.assertGreater(info["projection_delta_inf"], 0)
        self.assertLess(info["hard_residual_inf"], 1e-12)
        with h5py.File(self.root / "a/state.h5") as f:
            self.assertEqual(f["checkpoint/state/solution"].dtype, np.float64)
            self.assertIn("checkpoint/state/bernstein_leaf_paths", f)
        self.inputs.rename(self.root / "unavailable")
        restart = {"input": {"checkpoint": {"path": "../a/state.h5"}},
                   "solver": {"solve_phase": "reduced"}}
        split, info = self.solve("b", restart)
        self.assertTrue(info["warm_started"] and info["converged"])
        self.assertAlmostEqual(info["initial_displacement_norm"], np.linalg.norm(projected))
        self.assertEqual(info["al_subsolves"], 0)
        self.assertLess(info["projection_delta_inf"], 1e-12)
        np.testing.assert_allclose(split, baseline, atol=1e-9)
        self.assertGreater(np.linalg.norm(split - projected), 1e-5)
        restart["input"]["checkpoint"]["path"] = "../b/state.h5"
        restart["constraints"] = {"soft": self.soft(1000)}
        heavier, info = self.solve("next", restart)
        self.assertAlmostEqual(info["initial_displacement_norm"], np.linalg.norm(split))
        self.assertGreater(np.linalg.norm(heavier - split), 1e-5)
        self.assertLess(info["hard_residual_inf"], 1e-12)
        with h5py.File(self.root / "b/state.h5", "r+") as f:
            paths = f["checkpoint/state/bernstein_leaf_paths"]
            count = paths[5]
            paths[5] = 0
        self.assertIn("Invalid Bernstein leaf count", self.solve("invalid_tree", restart, success=False))
        with h5py.File(self.root / "b/state.h5", "r+") as f:
            f["checkpoint/state/bernstein_leaf_paths"][5] = count
            f["checkpoint/state/solution"][0, 0] = np.nan
        self.assertIn("Non-finite initial displacement", self.solve("invalid", restart, success=False))


if __name__ == "__main__":
    unittest.main()
