"""Printable PAAR15 Rev 2.1 fit sections. Only the two distributed body STL are needed.

Derived from Igniz / MosesIND PAAR15 V4 EVO, Thingiverse 5550605, CC BY-NC-SA 4.0.
Dimensions in mm; +Y toward the stock. No offsets are added to the mating faces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

import build_paar15_gt33 as cad


OUT = cad.CALIBRATION_DIR / "fit_sections"
# Source, Y limits, Z limits and rotation onto the bed. The middle pair is
# centred 40 mm forward of the rear pin. Keep both pin bores in one thin frame.
_MID = cad.REAR_PIN_Y - 40
CUTS = {
    "01_mid_lower": ("lower", _MID - 5, _MID + 5, -53.5, -15, (90, 0, 0)),
    "02_mid_upper": ("upper", _MID - 5, _MID + 5, -35, 29.8, (90, 0, 0)),
    "03_rear_lower": ("lower", 163, 196.6, -40, 20, (-90, 0, 0)),
    "04_rear_upper": ("upper", 163, 192, -30, 29.8, (90, 0, 0)),
    "05_pin_bridge": ("lower", -8, 196.6, -28.7, -16.7, (180, 0, 90)),
    "06_front_upper": ("upper", -5.4, 39.6, -35, 29.8, (90, 0, 0)),
}


def _body(folder, side):
    mesh = trimesh.load_mesh(folder / f"paar15_gt33_{side}.stl")
    if side == "upper":
        mesh.apply_transform(np.diag([1., -1., -1., 1.]))
    # Undo the STL centring using the rear stub, front rail and common rail top.
    lo, hi = mesh.bounds
    dy = cad.STUB_Y_END - hi[1] if side == "lower" else -43 - cad.GT33_NOSE_OFFSET_MM - lo[1]
    mesh.apply_translation([0, dy, 32.95 - hi[2]])
    return cad.tm_to_man(mesh)


def _cut(body, spec):
    _, y0, y1, z0, z1, _ = spec
    section = body ^ cad.box_man(-25, 25, y0, y1, z0, z1)
    if len(section.decompose()) != 1 or section.volume() <= 0:
        raise ValueError(f"Срез должен быть одним связным телом: {spec}")
    return section


def _on_bed(section, rotation):
    oriented = section.rotate(rotation)
    lo, hi = np.array(oriented.bounding_box()).reshape(2, 3)
    shift = -(lo + hi) / 2
    shift[2] = -lo[2]
    return oriented.translate(shift), shift


def assembled_sections(folder, assembly):
    """Place actual exported coupons back on the independently loaded GLB for auditing."""
    sections = {}
    for key, spec in CUTS.items():
        original = _cut(assembly[f"paar15_gt33_{spec[0]}"], spec)
        rotation = spec[-1]
        expected, shift = _on_bed(original, rotation)
        printed = cad.tm_to_man(trimesh.load_mesh(folder / f"{key}.stl"))
        # The public binary STL is rounded independently of the assembly mesh.
        difference = (printed - expected).volume() + (expected - printed).volume()
        if difference > 0.5 or len(printed.decompose()) != 1:
            raise ValueError(f"{key}: расхождение со срезом GLB {difference:.5f} мм³")
        rx, ry, rz = rotation
        sections[key] = printed.translate(-shift).rotate([0, 0, -rz]).rotate([0, -ry, 0]).rotate([-rx, 0, 0])
    return sections


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-dir", type=Path, default=cad.DEFAULT_OUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    bodies = {side: _body(args.body_dir, side) for side in ("lower", "upper")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in CUTS.items():
        section = _cut(bodies[spec[0]], spec)
        oriented, _ = _on_bed(section, spec[-1])
        mesh = cad.clean_for_binary_stl(cad.man_to_tm(oriented))
        path = args.out_dir / f"{name}.stl"
        mesh.export(path)
        report = cad.validate_stl(path)
        if (not report["watertight"] or not report["winding"] or report["degen"] or report["bnd"]
                or report["nm"] or abs(report["zmin"]) > cad.BED_EPS_MM or mesh.body_count != 1
                or not report["bed"]["brim_profiles"][8]["fits"]):
            raise ValueError(f"Ошибка сетки или размещения: {path}")
        print(f"{path.name}: {report['extents']} mm, {report['vol_cm3']:.2f} cm³")


if __name__ == "__main__":
    _main()
