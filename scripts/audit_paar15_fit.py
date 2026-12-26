"""Static fit audit of the Rev 2.1 preview and two PAAR15 accessory sets.

This is a measurement, not a physical fit verdict. No CAD or STL is modified.
Exit 0: report written (inspect REVIEW); 1: invalid or missing input.
"""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import trimesh

import build_paar15_gt33 as cad


_GLB = "paar15_gt33_assembly_preview.glb"
_BODY = {f"paar15_gt33_{s}" for s in ("lower", "upper", "mag_catch", "sling_plate_qsc", "buffer_tube_qsc")}
_PREVIEW = _BODY | {
    "mag_button1_right", "mag_button_2_left_ambi", "barrel_mount_shifted", "handguard_v2_shifted",
    "barrel_shifted", "simplified_stock_bit", "front_pin_shifted", "rear_pin_aligned", "rotary_m4_hopup_ref",
    "gt33_nose_bushing_15to12", "m4_magazine_shifted_ref", "ldx_gt33_upper_7075", "ldx_gt33_lower_7075",
}
_NEAR_MM = 2.0


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _preview(folder):
    scene = trimesh.load_scene(folder / _GLB)
    expected = {f"{name}.stl": _digest(folder / f"{name}.stl") for name in _BODY}
    if scene.metadata.get("stl_sha256") != expected:
        raise ValueError("GLB и пять STL не принадлежат одному экспорту")
    parts = {}
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        if name in parts:
            raise ValueError(f"Повторное вхождение {name}")
        mesh = scene.geometry[name]
        mesh.merge_vertices()
        parts[name] = cad.tm_to_man(mesh.apply_transform(matrix))
    if not _PREVIEW <= parts.keys():
        raise ValueError(f"Не хватает узлов GLB: {sorted(_PREVIEW - parts.keys())}")
    return parts


def _read_stl(path):
    return cad.tm_to_man(trimesh.load_mesh(path))


def _configurations(parts, files):
    preview = set(parts)
    shift = -cad.GT33_NOSE_OFFSET_MM
    for name in ("simplified_buttpad", "simplified_stock_latch", "right_selector_plug", "mag_release_link"):
        parts[name] = _read_stl(files / f"{name}.stl")
    for name in ("gasblock", "front_screw_plug", "bottom_rail", "barrel_square_nut_retainer", "left__right_rail"):
        parts[name] = _read_stl(files / f"{name}.stl").translate([0, shift, 0])
    parts["opposite_rail"] = parts["left__right_rail"].rotate([0, 180, 0])
    # Plain shanks only. No claims about head, nut, preload or printed tolerances.
    parts["M6_gauge"] = cad.cyl_y_man(3, -243.2 + shift, 200, cz=25)
    for y in (-21, -35):
        parts[f"M3_gauge_{abs(y)}"] = cad.cyl_x_man(1.5, -13, 13, y + shift, 18.05)
    common = set(parts) - {"barrel_shifted"}
    for name in ("extendable_barrel_pt1", "barrel_extention_+50mm"):
        parts[name] = _read_stl(files / f"{name}.stl").translate([0, shift, 0])
    for name in ("muzzle_device_p1", "muzzle_device_p2"):
        end = _read_stl(files / f"{name}.stl").translate([0, shift, 0])
        parts[name] = end
        parts[name + "_forward_50"] = end.translate([0, -50, 0])
    return {
        "preview": preview,
        "standard": common | {"barrel_shifted", "muzzle_device_p1", "muzzle_device_p2"},
        "plus_50": common | {"extendable_barrel_pt1", "barrel_extention_+50mm",
                             "muzzle_device_p1_forward_50", "muzzle_device_p2_forward_50"},
    }


def _measure(a, b):
    volume, box = cad.intersect_vol_bb(a, b)
    if volume > cad.OVERLAP_TOL_MM3:
        return {"overlap_mm3": round(volume, 9), "bounds_mm": box.round(5).tolist()}
    gap = a.min_gap(b, _NEAR_MM)
    if not 0 <= gap <= _NEAR_MM:
        raise ValueError(f"Недостоверное расстояние: {gap}")
    return {"gap_mm": round(gap, 6)} if gap < _NEAR_MM else {}


def _matrix(parts, configs):
    # The same two shapes have the same pose in every set they belong to.
    pairs = {pair for names in configs.values() for pair in combinations(sorted(names), 2)}
    boxes = {k: np.asarray(m.bounding_box()).reshape(2, 3) for k, m in parts.items()}
    findings = []
    for a, b in sorted(pairs):
        lo_a, hi_a = boxes[a]
        lo_b, hi_b = boxes[b]
        if (lo_a - hi_b >= _NEAR_MM).any() or (lo_b - hi_a >= _NEAR_MM).any():
            continue
        result = _measure(parts[a], parts[b])
        if result:
            findings.append({"parts": [a, b], **result})
    summary = {}
    for name, members in configs.items():
        overlaps = [row["parts"] for row in findings if "overlap_mm3" in row and members.issuperset(row["parts"])]
        n = len(members)
        summary[name] = {"members": sorted(members), "pairs": n * (n - 1) // 2, "overlaps": overlaps}
    return {"sets": summary, "distinct_pairs": len(pairs), "near_or_overlapping": findings}


def _feed(parts):
    # MPower 400.101_MP_M4_hopChamber_pl: OD only, not a reconstruction of the chamber.
    hop, mag = parts["rotary_m4_hopup_ref"], parts["m4_magazine_shifted_ref"]
    bottom = hop.bounding_box()[2]
    top = mag.bounding_box()[5]
    if top <= bottom:
        raise ValueError("Нет общей высоты шахты и магазина")
    center = cad._port_center(cad.man_to_tm(hop), (bottom + top) / 2)
    if center is None:
        raise ValueError("Не удалось определить ось подачи в GLB")
    trials = []
    for diameter in (8.0, 8.78, 8.80, 8.82):
        gauge = cad.cyl_z_man(diameter / 2, bottom, top, center[0], center[1], segs=360)
        for dx, dy in product((-0.1, 0.0, 0.1), repeat=2):
            result = _measure(gauge.translate([dx, dy, 0]), mag) or {"gap_at_least_mm": _NEAR_MM}
            trials.append({"od_mm": diameter, "dx_mm": dx, "dy_mm": dy, **result})
    return {"source": "https://mpairsoft.ru/product/kamera-hop-up-m4-mpower-plastik/",
            "scope": "Outer cylinder vs reference magazine only; assumed depth, X lateral, +Y toward stock",
            "xy_mm": center.round(6).tolist(), "z_mm": [bottom, top], "trials": trials}


def siris_scan(path):
    # Registration for Siris #778454 only. Preserve the pin's Z offset from the cylinder axis.
    siris = cad.b3d.import_step(str(path))
    if len(siris.solids()) != 1:
        raise ValueError("Неизвестная версия Siris #778454")
    return cad.tm_to_man(cad.shape_to_trimesh_mapped(siris.solids()[0], lambda p: [
        p.X() + 31, p.Y() - 56.5157 + cad.REAR_PIN_Y, p.Z() - 26.5777]))


def _comparison(parts, files, sources, refs):
    scan = siris_scan(refs / "references/Siris_Rui_778454_Gearbox_V2.STEP")
    atelier = cad.b3d.import_step(str(sources / "atelier_gearbox_v2/gearbox-v2.step"))
    if len(atelier.solids()) != 49:
        raise ValueError("Неизвестная версия Atelier #199120")
    shell = cad.tm_to_man(trimesh.util.concatenate([
        cad.shape_to_trimesh_mapped(s, lambda p: [p.X() + 0.457206, 170.01 - (p.Z() + 12.057392), p.Y() - 51.220797])
        for s in atelier.solids()[:2]]))
    latest = refs / "paar15_printables_1241899"
    lowers = {"original": _read_stl(files / "Lower_with_working_selector_detents_and_some_texturing.stl"),
              "wide": _read_stl(latest / "lower-for-fat-gearboxes-cyma-ec-specna.stl"),
              "microswitch": _read_stl(latest / "microswitch-v4-lower.stl")}
    tube = _read_stl(files / "buffer_tube_for_simplified_stock_just_fits_better.stl")
    old_rail = _read_stl(files / "unextended_rail_piece_no_supports_underside.stl").translate(
        [0, -cad.GT33_NOSE_OFFSET_MM, 0])
    return {
        "registration": "Cylinder axis + rear pin Y only. Siris vs Rev 2.1; Atelier shell vs stock PAAR15.",
        "siris_778454_vs_rev21": {k: _measure(scan, parts[k]) for k in (
            "paar15_gt33_lower", "paar15_gt33_upper", "paar15_gt33_mag_catch", "m4_magazine_shifted_ref", "M6_gauge")},
        "atelier_199120_vs_stock": {k: _measure(shell, v) for k, v in {
            **lowers, "rear_pin": _read_stl(files / "rear_pin_evo.stl"), "upper": _read_stl(files / "upper_05.stl"),
            "M6_gauge": cad.cyl_y_man(3, -243.2, 200, cz=25)}.items()},
        "stock_tube_vs_lowers": {k: _measure(tube, v) for k, v in lowers.items()},
        "vtulochka_vs_ldx": _measure(_read_stl(latest / "vtulochka.stl"), parts["ldx_gt33_upper_7075"]),
        "incompatible_rail": {k: _measure(old_rail, parts[k]) for k in ("handguard_v2_shifted", "gasblock")},
    }


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=cad.DEFAULT_SOURCES_DIR)
    parser.add_argument("--assembly-dir", type=Path, default=cad.DEFAULT_OUT_DIR)
    parser.add_argument("--compare-dir", type=Path, help="Optional local Printables references #778454 and #1241899")
    parser.add_argument("--output", type=Path, default=cad.DEFAULT_MEDIA_DIR / "cad_fit.json")
    args = parser.parse_args()
    files = args.sources_dir / "paar15_v4/files"
    parts = _preview(args.assembly_dir)
    configs = _configurations(parts, files)
    data = {"status": "REVIEW", "scope": "Static reference meshes, not physical fit or motion",
            "glb_sha256": _digest(args.assembly_dir / _GLB), "volume_threshold_mm3": cad.OVERLAP_TOL_MM3,
            "gap_cutoff_mm": _NEAR_MM, **_matrix(parts, configs), "feed_gauge": _feed(parts)}
    if args.compare_dir:
        data["comparison"] = _comparison(parts, files, args.sources_dir, args.compare_dir)
    args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for key, row in data["sets"].items():
        print(f"{key}: {row['pairs']} pairs, {len(row['overlaps'])} overlaps: {row['overlaps']}")
    print(f"REVIEW: {args.output}")


if __name__ == "__main__":
    _main()
