"""Run from the root with python -m unittest discover -s scripts (or simulation)."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import trimesh

import run_paar15_gt33_simulation as sim


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        paths = sim.resolve_paths(out_dir_override=tmp.name)
        self.body = paths["stl_dir"]
        self.glb = paths["glb_path"]

    def test_explicit_paths_cannot_borrow_a_different_assembly(self):
        missing = self.directory / "missing.glb"
        paths = sim.resolve_paths(str(missing), str(self.directory), str(self.directory))
        result = sim.run_3d_kinematic_suite(paths["glb_path"], paths["stl_dir"])
        self.assertEqual(result["cad_status"], "FAIL")
        self.assertEqual(result["mesh_status"], "FAIL")
        self.assertFalse(result["all_pass"])

    def test_no_glb_cannot_claim_a_measured_section(self):
        result = sim.run_3d_kinematic_suite(None, self.body)
        self.assertEqual(result["mesh_status"], "PASS")
        self.assertEqual(result["cad_status"], "SKIP")
        self.assertFalse(result["all_pass"])
        self.assertEqual(sim.run_gearbox_strength_suite(result.get("section"))["spring_cases"], [])

    def test_damaged_and_missing_stls_are_not_omitted(self):
        broken, open_mesh = sim.BODY_FILES[:2]
        (self.directory / broken).write_bytes(b"bad mesh")
        mesh = trimesh.creation.box()
        mesh.apply_translation([0, 0, 0.5])
        mesh.update_faces(list(range(len(mesh.faces) - 1)))
        mesh.export(self.directory / open_mesh)
        rows = sim.audit_stls(self.directory)
        self.assertEqual({r["file"] for r in rows if not r["pass"]}, set(sim.BODY_FILES))
        self.assertFalse(rows[1]["watertight"])

    def test_invalid_glb_fails_without_analytical_fallback(self):
        path = self.directory / sim.GLB_NAME
        for content in (b"not a GLB", trimesh.Scene(trimesh.creation.box()).export(file_type="glb")):
            path.write_bytes(content)
            result = sim.run_3d_kinematic_suite(path, self.body)
            self.assertEqual(result["cad_status"], "FAIL")
            self.assertNotIn("section", result)
            self.assertFalse(result["all_pass"])

    def test_export_and_trajectory_checks(self):
        if self.glb is None:
            self.skipTest("Generate the local reference assembly first")
        result = sim.run_3d_kinematic_suite(self.glb, self.body)
        self.assertEqual(result["assembly_match"], "PASS")
        self.assertTrue(result["all_pass"], result.get("reason"))
        self.assertTrue(all(f["vs_hopup_mm3"] == 0 for f in result["mag_trajectory_frames"]))
        self.assertTrue(result["mag_trajectory_frames"])
        rest = result["mag_stroke_frames"][0]
        self.assertEqual(rest["mag_seated_mm3"], 0)
        self.assertGreater(rest["mag_stop_1mm_mm3"], 0)
        self.assertGreater(result["mag_seated_clearance_mm"], 0)
        self.assertLessEqual(result["mag_release_dropfree_stroke_mm"], 2.5)
        cases = sim.run_structural_mechanics(result["mount"])["load_cases"]
        self.assertTrue(all(c["gt33_tail_load_N"] is None for c in cases))
        high = next(c for c in cases if c["load_N"] == 300)
        self.assertGreater(high["min_sf"], 1)
        self.assertLess(high["required_couple_arm_mm"], result["mount"]["overlap_mm"])
        self.assertGreater(result["mount"]["tube"]["y_mm"], result["mount"]["bolt_y_mm"])

    def test_removed_tooth_or_penetrating_tooth_is_not_a_lock(self):
        if self.glb is None:
            self.skipTest("Generate the local reference assembly first")
        for shift in (-1.5, 2.5):
            with self.subTest(shift=shift):
                scene = trimesh.load(str(self.glb), force="scene")
                scene.geometry["paar15_gt33_mag_catch"].apply_translation([shift, 0, 0])
                path = self.directory / sim.GLB_NAME
                scene.export(path)
                result = sim.run_3d_kinematic_suite(path, self.body)
                self.assertFalse(result["mag_stroke_frames"][0]["pass"])
                self.assertEqual(result["cad_status"], "FAIL")
                self.assertNotIn("mount", result)

    def test_colliding_reference_hop_cannot_pass_the_magazine_sweep(self):
        if self.glb is None:
            self.skipTest("Generate the local reference assembly first")
        scene = trimesh.load(str(self.glb), force="scene")
        # Force solid overlap even though the unaffected parts come from the valid assembly.
        scene.geometry["rotary_m4_hopup_ref"] = scene.geometry["m4_magazine_shifted_ref"].copy()
        path = self.directory / sim.GLB_NAME
        scene.export(path)
        result = sim.run_3d_kinematic_suite(path, self.body)
        self.assertTrue(
            any(f["vs_hopup_mm3"] > 0 and not f["drop_free_pass"] for f in result["mag_trajectory_frames"])
        )
        self.assertEqual(result["cad_status"], "FAIL")
        self.assertFalse(result["all_pass"])

    def test_replaced_but_watertight_mesh_is_not_the_verified_export(self):
        if self.glb is None:
            self.skipTest("Generate the local reference assembly first")
        for name in sim.BODY_FILES:
            (self.directory / name).write_bytes((self.body / name).read_bytes())
        box = trimesh.creation.box()
        box.apply_translation([0, 0, 0.5]).export(self.directory / sim.BODY_FILES[0])
        result = sim.run_3d_kinematic_suite(self.glb, self.directory)
        self.assertEqual(result["mesh_status"], "PASS")
        self.assertEqual(result["assembly_match"], "FAIL")
        self.assertFalse(result["all_pass"])


class ModelTests(unittest.TestCase):
    def test_exit_is_not_a_piston_impact(self):
        r = sim.simulate_shot_1d(1193.6, 0.054, 0.363, 0.00028, record=True)
        self.assertLess(r["piston_pct_at_exit"], 100)
        self.assertIsNone(r["t_impact_ms"])
        samples = r["trace"]
        self.assertTrue(all(left[0] < right[0] for left, right in zip(samples, samples[1:])))
        self.assertEqual(samples[-1][3], 358.0)
        self.assertAlmostEqual(r["energy_J"], 0.5 * 0.00028 * samples[-1][4] ** 2, delta=0.0003)

    def test_no_exit_is_not_a_zero_energy_observation(self):
        with self.assertRaises(ArithmeticError):
            sim.simulate_shot_1d(1, 0.054, 0.363, 0.00028)

    def test_incompatible_timing_inputs_change_the_sign(self):
        cases = sim.timing_scenarios(
            {k: {"F_cocked_N": f} for k, f in [("Stock_M115_120", 106), ("SHS_M130", 131), ("M140", 156)]}
        )
        for run in cases.values():
            margins = [r["margin_ms"] for r in run["cases"]]
            self.assertLess(min(margins), 0)
            self.assertGreater(max(margins), 0)

    def test_missing_sections_do_not_produce_a_strength_rating(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sim.run_structural_mechanics(None)["load_cases"], [])

    def test_bending_excludes_voids_and_uses_the_neutral_axis(self):
        square = sim.manifold3d.CrossSection.square
        tube = square([10, 20], True) - square([6, 16], True)
        ix, wx = sim._section_modulus(tube.translate([4, -13]))
        expected = (10 * 20**3 - 6 * 16**3) / 12
        self.assertAlmostEqual(ix, expected)
        self.assertAlmostEqual(wx, expected / 10)
