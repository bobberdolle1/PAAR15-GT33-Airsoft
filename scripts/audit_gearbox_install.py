"""Finite rigid-body installation trials, not a physical fit or function verdict.

Uses the LDT/LDX gel gearbox from the GLB and optionally a second gel reference
or an actual, registered shell. The standard airsoft V2 is not used here.
"""

from __future__ import annotations

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np

import audit_paar15_fit as fit
import build_paar15_gt33 as cad
import generate_fit_sections as coupons


LOWER, UPPER = "paar15_gt33_lower", "paar15_gt33_upper"
BOTTOM, TOP = "ldx_gt33_lower_7075", "ldx_gt33_upper_7075"
HOP, MAG = "rotary_m4_hopup_ref", "m4_magazine_shifted_ref"
FRONT, REAR = "front_pin_shifted", "rear_pin_aligned"
ZERO = (0, 0, 0)


def _samples(points, pitch):
    yield points[0]
    for a, b in zip(points, points[1:]):
        n = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / pitch))
        yield from np.linspace(a, b, n + 1)[1:]


def _route(parts, moving, fixed, points, pitch=2):
    """Record first, last and worst sampled collision per pair, not a continuous sweep."""
    hits = {}
    boxes = {k: np.array(parts[k].bounding_box()).reshape(2, 3) for k in (*moving, *fixed)}
    for count, delta in enumerate(_samples(points, pitch), 1):
        for name in moving:
            low, high = boxes[name] + delta
            moved = None
            for other in fixed:
                lo, hi = boxes[other]
                if (high <= lo).any() or (low >= hi).any():
                    continue
                if moved is None:
                    moved = parts[name].translate(delta)
                volume, box = cad.intersect_vol_bb(moved, parts[other])
                if volume <= cad.OVERLAP_TOL_MM3:
                    continue
                offset = np.round(delta, 5).tolist()
                key = (name, other)
                if key not in hits:
                    hits[key] = {"pair": key, "first_mm": offset, "count": 0, "peak_mm3": 0.0}
                row = hits[key]
                row["last_mm"] = offset
                row["count"] += 1
                if volume > row["peak_mm3"]:
                    row.update(peak_mm3=volume, peak_mm=offset, bounds_mm=box.round(5).tolist())
    for row in hits.values():
        row["peak_mm3"] = round(row["peak_mm3"], 9)
    return {"moving": moving, "fixed": fixed, "waypoints_mm": points, "max_step_mm": pitch,
            "samples": count, "collisions": list(hits.values())}


def _installation(parts, shell):
    # Compare separate hypotheses. A collision in one is not proof no other route exists.
    start = int(np.ceil(parts[LOWER].bounding_box()[5] - min(parts[s].bounding_box()[2] for s in shell))) + 2
    result = {"straight_down": _route(parts, shell, [LOWER], [(0, 0, start), ZERO])}
    if shell == [BOTTOM, TOP]:
        result["split_lower"] = _route(parts, [BOTTOM], [LOWER],
                                        [(0, -9, start), (0, -9, 24), (0, 0, 24), ZERO], 1)
        result["split_upper"] = _route(parts, [TOP], [LOWER, BOTTOM],
                                        [(0, -10, 62), (0, -10, 0), ZERO], 1)
    result["slide_upper"] = _route(parts, [UPPER, HOP, "barrel_mount_shifted"],
                                    [LOWER, "gt33_nose_bushing_15to12", *shell], [(0, -cad.UPPER_SLIDE_MM, 0), ZERO], 1)
    result["rear_pin"] = _route(parts, [REAR], [LOWER, UPPER, *shell], [(-40, 0, 0), ZERO], 1)
    result["front_pin"] = _route(parts, [FRONT], [LOWER, UPPER, HOP, *shell], [(-40, 0, 0), ZERO], 1)
    return result


def _coupon_trials(parts, shell):
    mid, band, back, cap, frame, nose = coupons.CUTS
    return {
        "mid_lower": _route(parts, [mid], shell, [(0, 0, -70), ZERO]),
        "mid_upper": _route(parts, [band], shell + [mid], [(0, 80, 0), ZERO]),
        # Same band as a loose gauge, moving past the side lug toward the nose.
        "band_forward": _route(parts, [band], shell, [ZERO, (0, -66, 0)], 1),
        "rear_pair": _route(parts, [back, cap], shell, [(0, 42, 0), ZERO], 1),
        "frame": _route(parts, [frame], shell, [(0, 0, -78), ZERO]),
        "front": _route(parts, [nose, HOP], shell + [frame], [(0, -48, 0), ZERO], 1),
    }


def _height_trials(parts):
    # Only the two extreme surfaces are known. Translate the two local LDX
    # patches independently, not the cylinder, rear pin or complete gearbox.
    front = parts[TOP] ^ cad.box_man(-20, 20, 31.5, 50, -30, 30)
    bounds = front.bounding_box()
    height = bounds[5] - bounds[2]
    photo = 38.9  # Reading, not a CAD datum or tolerance.
    patches = {"crest": front ^ cad.box_man(-20, 20, 31, 51, 12, 30),
               "base": front ^ cad.box_man(-20, 20, 31, 51, -30, -12)}
    tests = []
    targets = (UPPER, LOWER, "M6_gauge", MAG, "06_front_upper", "05_pin_bridge")
    for reading in (height, photo - 1, photo - 0.5, photo, photo + 0.5, photo + 1):
        for fraction in ((0.5,) if reading == height else (0, 0.5, 1)):
            checks = {}
            for label, patch in patches.items():
                dz = (reading - height) * (fraction if label == "crest" else fraction - 1)
                probe = patch.translate([0, 0, dz])
                checks[label] = {"shift_z_mm": round(dz, 5), "contacts": {
                    k: fit._measure(probe, parts[k]) or {"gap_at_least_mm": fit._NEAR_MM} for k in targets}}
            tests.append({"height_mm": round(reading, 5), "fraction_above": fraction, **checks})
    return {"scope": "LDX extreme patches at Y=31.5..50; scenarios, not measurements of GT3.3",
            "ldx_height_mm": round(height, 5), "photo_height_mm": photo, "trials": tests}


def _length_trials(parts):
    # The tube is supported by the printed stub. Probe only the rear bulkhead,
    # not a fictitious Arcturus extension. Retain the pin datum at every length.
    wall = parts[LOWER] ^ cad.box_man(-22, 22, cad.STUB_Y_START, cad.STUB_Y_END + 1, -50, 36)
    rear = {k: parts[k] ^ cad.box_man(-20, 20, 185, 210, -40, 35) for k in (BOTTOM, TOP)}
    front = parts[TOP] ^ cad.box_man(-20, 20, 25, 50, -35, 35)
    rear_tests, front_tests = [], []
    for delta in (-1, -0.5, 0, 0.5, 1):
        rear_tests.append({"extra_length_mm": delta, **{
            k: fit._measure(tail.translate([0, delta, 0]), wall) for k, tail in rear.items()}})
        nose = front.translate([0, -delta, 0])
        ring = parts["gt33_nose_bushing_15to12"].translate([0, -delta, 0])
        front_tests.append({"extra_length_mm": delta, "nose_to_chamber": fit._measure(nose, parts[HOP]),
                            "ring_to_chamber": fit._measure(ring, parts[HOP])})
    return {"scope": "Independent LDX end patches; positive = longer. Ring follows nose, chamber fixed. No Arcturus cut assumed.",
            "rear_pin_to_wall_mm": round(cad.STUB_Y_START - cad.REAR_PIN_Y, 5),
            "rear_pin_to_shell_end_mm": {k: round(v.bounding_box()[4] - cad.REAR_PIN_Y, 5) for k, v in rear.items()},
            "rear_to_wall": rear_tests, "front_to_chamber": front_tests}


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=cad.DEFAULT_SOURCES_DIR)
    parser.add_argument("--assembly-dir", type=Path, default=cad.DEFAULT_OUT_DIR)
    parser.add_argument("--sections-dir", type=Path, default=coupons.OUT)
    parser.add_argument("--siris", type=Path, help="Unmodified Siris #778454 repair STEP")
    parser.add_argument("--aligned-shell", type=Path, help="Closed STL in assembly mm: cylinder at X=Z=0, rear pin Y=170.45, +Y aft")
    parser.add_argument("--output", type=Path, default=cad.DEFAULT_MEDIA_DIR / "gearbox_install.json")
    args = parser.parse_args()
    parts = fit._preview(args.assembly_dir)
    sets = fit._configurations(parts, args.sources_dir / "paar15_v4/files")
    sections = coupons.assembled_sections(args.sections_dir, parts)
    parts.update(sections)
    models = {"LDX": [BOTTOM, TOP]}
    inputs = {fit._GLB: fit._digest(args.assembly_dir / fit._GLB)}
    for name in sections:
        inputs[name] = fit._digest(args.sections_dir / f"{name}.stl")
    for key, path, load in [("Siris_778454", args.siris, fit.siris_scan),
                            ("registered_STL", args.aligned_shell, fit._read_stl)]:
        if path:
            parts[key] = load(path)
            lo, hi = np.array(parts[key].bounding_box()).reshape(2, 3)
            pin = np.array([0, cad.REAR_PIN_Y, cad.REAR_PIN_Z])
            if not (np.all(lo < pin) and np.all(hi > pin) and hi[2] > 0):
                raise ValueError(f"{path.name}: проверьте единицы, ось цилиндра и привязку заднего пина")
            inputs[key] = fit._digest(path)
            models[key] = [key]
    configs, motion = {}, {}
    for name, shell in models.items():
        for k, members in sets.items():
            configs[f"{name}/{k}"] = (members - {BOTTOM, TOP}) | set(shell)
        for i, pair in enumerate(batched(sections, 2, strict=True), 1):
            extra = ([], [REAR], [REAR, FRONT, HOP])[i - 1]
            configs[f"{name}/pair_{i}"] = {*shell, *pair, *extra}
        motion[name] = {"assembly": _installation(parts, shell), "coupons": _coupon_trials(parts, shell)}
    sweep = cad.ldx_lug_sweep(parts[TOP])
    targets = {"upper_glb": parts[UPPER], "upper_stl": coupons._body(args.assembly_dir, "upper"),
               "02_mid_upper": sections["02_mid_upper"], "04_rear_upper": sections["04_rear_upper"]}
    data = {"status": "REVIEW", "scope": "Rigid envelopes, sampled paths except the LDX lug gauge; not physical fit or function",
            "ldx_lug_sweep": {"travel_mm": cad.UPPER_SLIDE_MM, "target_gap_mm": cad.LDX_LUG_CLEARANCE_MM,
                              "bounds_mm": np.round(sweep.bounding_box(), 6).tolist(),
                              "contacts": {name: fit._measure(sweep, obj) for name, obj in targets.items()}},
            "input_sha256": inputs, "volume_threshold_mm3": cad.OVERLAP_TOL_MM3, "gap_cutoff_mm": fit._NEAR_MM,
            "static": fit._matrix(parts, configs), "motion": motion,
            "front_height": _height_trials(parts), "end_lengths": _length_trials(parts)}
    args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for name, groups in motion.items():
        for group, paths in groups.items():
            for key, trial in paths.items():
                hits = [(r["pair"], r["peak_mm3"]) for r in trial["collisions"]]
                print(f"{name}/{group}/{key}: {trial['samples']} samples; peak overlaps (mm³): {hits}")
    print(f"REVIEW: {args.output}")


if __name__ == "__main__":
    _main()
