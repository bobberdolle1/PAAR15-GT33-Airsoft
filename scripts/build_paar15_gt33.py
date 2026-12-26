#!/usr/bin/env python3
"""
PAAR15 V4 EVO → GT3.3 PRO, инженерный прототип Rev 2.1.
Пять STL, сборка GLB и шесть видов с расчётами по треугольным сеткам.
LDX и магазин — референсы STEP, хоп — условная модель. Проверки отдельных
пар не доказывают совместимость, ход механизмов или прочность сборки.

Публикация: stl/body/ и media/. Рабочий проект: cad/paar15_gt33_output/.
Place upstream third-party CAD files in <repo_root>/sources/ (or pass --sources-dir):
  - sources/paar15_v4/files/*.stl          (Igniz / MosesIND, Thingiverse #5550605)
  - sources/ldx_gearbox/LDX.stp            (MeowCha, GrabCAD)
  - sources/atelier_m4/M4 Assemblage.step  (Atelier de JB, Printables #199117 / GrabCAD)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path
import numpy as np
import trimesh
import manifold3d
from scipy.spatial import ConvexHull

import build123d as b3d
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle


# ==============================================================================
# PARAMETRIC CONFIGURATION (Edit here if caliper values change)
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEV_LAYOUT = SCRIPT_DIR.name == "cad"
DEFAULT_SOURCES_DIR = REPO_ROOT / "sources"
DEFAULT_OUT_DIR = SCRIPT_DIR / "paar15_gt33_output" if DEV_LAYOUT else REPO_ROOT / "stl" / "body"
CALIBRATION_DIR = REPO_ROOT / "stl" if DEV_LAYOUT else REPO_ROOT / "stl" / "calibration"
DEFAULT_BUSHING_STL = CALIBRATION_DIR / "gt33_nose_bushing_15to12.stl"
DEFAULT_MEDIA_DIR = DEFAULT_OUT_DIR if DEV_LAYOUT else REPO_ROOT / "media"

# ASSUMED: проектный сдвиг переднего узла, не замер этой сборки.
GT33_NOSE_OFFSET_MM = 4.60

# Clean planar stretch bands:
# - Lower: Y=[77.95, 78.30] is STRICTLY inside the solid magwell rear wall (magwell <=77.90,
#          mag_release_link >=78.40, right oval mag button hole Y=[79.80, 87.80] center 83.80).
#          Result: magwell + front pin shift -4.60 mm, rear magwell wall thickens 1.9 -> 6.5 mm,
#          left mag-catch slot lengthens +4.60 mm; rear stem outside stretch band.
LOWER_STRETCH_Y0 = 77.95
LOWER_STRETCH_Y1 = 78.30

# - Upper: strictly inside flat Picatinny slot floor Y=[95.0, 100.0] (zero tooth distortion)
UPPER_STRETCH_Y0 = 95.37
UPPER_STRETCH_Y1 = 99.13

# - Mag Catch (in native STL coords): straight 5.9x3.0 mm bar between front tooth (Y<=98.15) & rear stem (Y>=116.20)
MAG_CATCH_STRETCH_Y0 = 104.00
MAG_CATCH_STRETCH_Y1 = 110.00

# ASSUMED: Mag Catch & Button assembly transforms
MC_ASM_OFFSET = (13.00, -35.30, -83.60)   # after Ry(+90 deg)
MAG_RELEASE_STROKE_MM = 2.50              # second sample along +X, no sweep
CATCH_TIP_X_MM = 9.50                    # floor of the reference recess: X=9.252
REAR_SEAM_RELIEF_MM = 0.12               # local assembly allowance, not a printer tolerance
UPPER_SLIDE_MM = 202.0
LDX_LUG_CLEARANCE_MM = 0.40             # local clearance to the swept lug, not the whole shell

# Rear pin hole alignment to real LDX.stp (stock PAAR15 was Y=170.01, Z=-22.58, Ø5.96; LDX is Y=170.45, Z=-22.05, Ø6.28)
REAR_PIN_Y = 170.45
REAR_PIN_Z = -22.05
REAR_PIN_BORE_D = 6.25

# Rear QSC + buffer-tube mount geometry
QSC_BORE_DIAMETER_MM = 19.00              # +1.0 mm over Ø18.0 LDX bayonet ears
LOWER_STUB_OD_MM = 30.00
SOCKET_ID_MM = LOWER_STUB_OD_MM + 0.40    # +0.20 mm radial slip fit
STUB_Y_START = 194.30                     # meets Lower rear bulkhead (LDX rear = 193.66 -> 0.64 mm clean gap)
STUB_Y_END = 221.00                       # stock stop at 221.5

# The tenon continues on both sides of the cable duct.
TENON_HALF_X = 10.00
TENON_Z_BOTTOM = -26.50
TENON_Y_END = 220.80

# External M5×50, two 1 mm washers and DIN 985 M5. No counterbores in the bearing pads.
BOLT_Z = -17.50
BOLT_Y = 211.30
BOLT_CLEARANCE_D = 5.30
CHEEK_HALF_X = 20.50
COLLAR_Y0 = 201.35
COLLAR_Y1 = STUB_Y_END + 0.25             # keep the rib junction clear of the source STL seam at 221.30

# Dedicated T238 rear wiring tunnel under tenon -> buffer_tube bottom channel
WIRE_HALF_X = 4.00
WIRE_Z_BOT = -29.50
WIRE_Z_TOP = -23.50

# Flyingbear Ghost 6 + Zohan safe printable envelope (mm)
FB6_SAFE_X = 230.0
FB6_SAFE_Y = 190.0
FB6_SAFE_Z = 195.0

BED_EPS_MM = 1e-4  # только численная погрешность STL float32
SHRINKAGE_XY = 0.995
BRIM_GAP_MM = 0.10
BRIMS_MM = (8, 10)
OVERLAP_TOL_MM3 = 1e-4

# ASSUMED: регистрация референса LDX.stp в системе PAAR15.
LDX_DX, LDX_DY, LDX_DZ = 0.0, 100.0, 0.0


# ==============================================================================
# MANIFOLD3D & TRIMESH HELPERS
# ==============================================================================
def _require_solid(man: manifold3d.Manifold, name: str) -> manifold3d.Manifold:
    status = man.status()
    if status != manifold3d.Error.NoError or man.is_empty():
        raise ValueError(f"{name}: ошибка manifold3d ({status}) или пустое тело")
    volume = man.volume()
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError(f"{name}: недопустимый объём {volume} мм³")
    return man


def tm_to_man(m: trimesh.Trimesh) -> manifold3d.Manifold:
    mesh = manifold3d.Mesh(
        vert_properties=np.asarray(m.vertices, dtype=np.float32),
        tri_verts=np.asarray(m.faces, dtype=np.uint32),
    )
    return _require_solid(manifold3d.Manifold(mesh), m.metadata.get("file_name", "Сетка"))


def man_to_tm(man: manifold3d.Manifold) -> trimesh.Trimesh:
    mesh = _require_solid(man, "Конвертация в сетку").to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(mesh.tri_verts, dtype=np.int64),
        process=False,
    )


def clean_for_binary_stl(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    """Подобрать минимальное упрощение для экспорта в float32."""
    v32 = np.asarray(tm.vertices, dtype=np.float32)
    f32 = np.asarray(tm.faces, dtype=np.uint32)
    m = manifold3d.Mesh(vert_properties=v32, tri_verts=f32)
    m.merge()
    man = _require_solid(manifold3d.Manifold(m), "Экспорт STL")
    for tol in (0.0, 5e-4, 2e-3, 5e-3, 1e-2):
        cand = man.simplify(tol) if tol > 0 else man
        cm = _require_solid(cand, f"Упрощение STL {tol}").to_mesh()
        out = trimesh.Trimesh(
            vertices=np.asarray(cm.vert_properties[:, :3], dtype=np.float32).astype(np.float64),
            faces=np.asarray(cm.tri_verts, dtype=np.int64),
            process=True,
        )
        if out.is_watertight and out.is_winding_consistent and not (out.area_faces <= 1e-10).any():
            return out
    raise ValueError("Не удалось получить замкнутый STL без вырожденных граней")


def box_man(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> manifold3d.Manifold:
    return manifold3d.Manifold.cube([x1 - x0, y1 - y0, z1 - z0], False).translate([x0, y0, z0])


def cyl_y_man(radius: float, y0: float, y1: float, cx: float = 0.0, cz: float = 0.0, segs: int = 72) -> manifold3d.Manifold:
    c = manifold3d.Manifold.cylinder(y1 - y0, radius, radius, segs, False)
    return c.rotate([-90.0, 0.0, 0.0]).translate([cx, y0, cz])


def cyl_x_man(radius: float, x0: float, x1: float, cy: float = 0.0, cz: float = 0.0, segs: int = 48) -> manifold3d.Manifold:
    c = manifold3d.Manifold.cylinder(x1 - x0, radius, radius, segs, False)
    return c.rotate([0.0, 90.0, 0.0]).translate([x0, cy, cz])


def cyl_z_man(radius: float, z0: float, z1: float, cx: float = 0.0, cy: float = 0.0, segs: int = 48) -> manifold3d.Manifold:
    c = manifold3d.Manifold.cylinder(z1 - z0, radius, radius, segs, False)
    return c.translate([cx, cy, z0])


def ldx_lug_sweep(ldx_upper: manifold3d.Manifold) -> manifold3d.Manifold:
    """Continuous envelope of the exposed LDX side lug in the upper's frame."""
    # Isolate the boss near Y=74.8, excluding the adjacent screw at Y=69.5.
    # The upper approaches from -Y: relative to it the lug travels from +Y to rest.
    lug = ldx_upper ^ box_man(-12, -9.5, 73, 77, -19, -15.5)
    x0, y0, z0, x1, y1, z1 = _require_solid(lug, "Боковой выступ LDX").bounding_box()
    return box_man(x0, x1, y0, y1 + UPPER_SLIDE_MM, z0, z1)


def relieve_rear_seam(upper: manifold3d.Manifold, lower: manifold3d.Manifold) -> manifold3d.Manifold:
    """Follow the rear mating surface, not the bounding box of the two thin overlaps."""
    rear = lower ^ box_man(-18, 18, 164, 194, -15.5, 15.5)
    d = REAR_SEAM_RELIEF_MM
    tool = rear.minkowski_sum(box_man(-d, d, -d, d, -d, d))
    return upper - _require_solid(tool, "Припуск заднего стыка")


def stretch_along_neg_y(man: manifold3d.Manifold, y0: float, y1: float, delta: float, eps: float = 0.06) -> manifold3d.Manifold:
    """
    Smoothly lengthen a manifold in the -Y (forward/muzzle) direction by `delta` mm
    using an exact C0-continuous affine stretch of the slab [y0, y1]:
      - Y > y1: unchanged
      - Y < y0: translated by (0, -delta, 0)
      - Y in [y0, y1]: affinely mapped to [y0 - delta, y1]
    """
    bb = man.bounding_box()
    xm, ym, zm, xM, yM, zM = [float(v) for v in bb]
    pad = 10.0

    rear = man ^ box_man(xm - pad, xM + pad, y1 - eps, yM + pad, zm - pad, zM + pad)
    front = (man ^ box_man(xm - pad, xM + pad, ym - pad, y0 + eps, zm - pad, zM + pad)).translate([0.0, -delta, 0.0])
    slab_raw = man ^ box_man(xm - pad, xM + pad, y0, y1, zm - pad, zM + pad)
    for name, part in (("перед", front), ("полоса", slab_raw), ("зад", rear)):
        _require_solid(part, f"Растяжение: {name}")
    sy = (y1 - y0 + delta + 2.0 * eps) / (y1 - y0)
    slab = slab_raw.translate([0.0, -y1, 0.0]).scale([1.0, sy, 1.0]).translate([0.0, y1 + eps, 0.0])

    return front + slab + rear


def intersect_vol_bb(ma: manifold3d.Manifold, mb: manifold3d.Manifold) -> tuple[float, np.ndarray | None]:
    _require_solid(ma, "Первый операнд пересечения")
    _require_solid(mb, "Второй операнд пересечения")
    inter = ma ^ mb
    status = inter.status()
    if status != manifold3d.Error.NoError:
        raise ValueError(f"Ошибка пересечения manifold3d: {status}")
    if inter.is_empty():
        return 0.0, None
    volume = float(inter.volume())
    bb = np.asarray(inter.bounding_box()).reshape(2, 3)
    if not math.isfinite(volume) or volume < -OVERLAP_TOL_MM3 or not np.isfinite(bb).all():
        raise ValueError(f"Недостоверное пересечение: V={volume}, bbox={bb}")
    # Касание даёт знакопеременный остаток округления; сохраняем bbox границы.
    return max(0.0, volume), bb


def _overlap_status(volume: float) -> str:
    return "в допуске" if volume <= OVERLAP_TOL_MM3 else "ПРЕВЫШЕНИЕ"


def _gap_label(ma: manifold3d.Manifold, mb: manifold3d.Manifold) -> str:
    """Минимум по сеткам, не осевой зазор и не свидетельство контакта."""
    limit = 5.0
    gap = _require_solid(ma, "Сетка A").min_gap(_require_solid(mb, "Сетка B"), limit)
    if not 0 <= gap <= limit:
        raise ValueError(f"Недостоверная дистанция между сетками: {gap}")
    return f"≥{limit:g}" if gap == limit else f"{gap:.4f}"


def _port_center(mesh: trimesh.Trimesh, z: float) -> np.ndarray | None:
    """Центр меньшего замкнутого контура по МНК; только однозначное круглое сечение."""
    section = mesh.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, z])
    if section is None or not section.is_closed:
        return None
    loops = section.discrete
    if len(loops) != 2:
        return None
    inner, outer = sorted(loops, key=lambda p: np.prod(np.ptp(p[:, :2], axis=0)))
    xy = inner[:-1, :2]
    if len(xy) < 12 or not (np.all(xy.min(0) > outer[:, :2].min(0)) and np.all(xy.max(0) < outer[:, :2].max(0))):
        return None
    fit, _, rank, _ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], np.sum(xy**2, axis=1), rcond=None)
    if rank != 3 or np.ptp(np.linalg.norm(xy - fit[:2], axis=1)) > 0.03:
        return None
    return fit[:2]


def shape_to_trimesh_mapped(shape: b3d.Shape, map_fn) -> trimesh.Trimesh:
    BRepMesh_IncrementalMesh(shape.wrapped, 0.08, False, 0.25, True)
    verts, faces, v_off = [], [], 0
    exp = TopExp_Explorer(shape.wrapped, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(f, loc)
        if poly is not None:
            trsf = loc.Transformation()
            n_nodes = poly.NbNodes()
            for i in range(1, n_nodes + 1):
                p = poly.Node(i).Transformed(trsf)
                verts.append(map_fn(p))
            rev = (f.Orientation() == 1)
            for i in range(1, poly.NbTriangles() + 1):
                a, b, c = poly.Triangle(i).Get()
                faces.append([v_off + a - 1, v_off + c - 1, v_off + b - 1] if rev else [v_off + a - 1, v_off + b - 1, v_off + c - 1])
            v_off += n_nodes
        exp.Next()
    m = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    # STEP: после сварки вершин на полюсах могут остаться нулевые треугольники.
    m.update_faces(m.nondegenerate_faces())
    trimesh.repair.fix_normals(m)
    if not m.is_volume:
        raise ValueError("Тесселяция STEP не образует замкнутый ориентированный объём")
    return m


def build_rotary_m4_hopup_manifold() -> manifold3d.Manifold:
    """
    ASSUMED: условная оболочка роторного M4 Hop-Up и канала подачи.
    Координаты проектные; конкретную камеру и контакт с LDX не моделируют.
    """
    body = cyl_y_man(6.00, -19.50, 30.50, 0.0, 0.0, segs=64)
    dial = cyl_y_man(9.75, 15.50, 25.50, 0.0, 0.0, segs=64)
    feed = cyl_z_man(4.00, -23.50, 0.0, 0.0, 21.53 - GT33_NOSE_OFFSET_MM, segs=48)
    wings = box_man(-9.00, 9.00, 10.00, 26.00, -2.00, 2.00)
    arm = box_man(-4.00, 4.00, -5.00, 26.00, 0.00, 11.00)
    solid = body + dial + feed + wings + arm
    # Hollow barrel bore + BB feed channel for accurate cross-section display
    bore = cyl_y_man(3.10, -20.0, 31.0, 0.0, 0.0, segs=36)
    bb_ch = cyl_z_man(3.10, -24.0, 0.0, 0.0, 21.53 - GT33_NOSE_OFFSET_MM, segs=36)
    return solid - bore - bb_ch


def orient_for_print(tm: trimesh.Trimesh, rot_xyz_deg: tuple[float, float, float]) -> trimesh.Trimesh:
    out = tm.copy()
    rx, ry, rz = [math.radians(a) for a in rot_xyz_deg]
    R = trimesh.transformations.euler_matrix(rx, ry, rz, axes="sxyz")
    out.apply_transform(R)
    bb = out.bounds
    out.apply_translation([-0.5 * (bb[0, 0] + bb[1, 0]), -0.5 * (bb[0, 1] + bb[1, 1]), -bb[0, 2]])
    return out


def optimal_bed_angle(tm: trimesh.Trimesh, bed_x: float = FB6_SAFE_X, bed_y: float = FB6_SAFE_Y, bed_z: float = FB6_SAFE_Z) -> dict:
    """Проверка одной детали. Запасы — полные остатки по осям, не на сторону."""
    z_h = float(tm.extents[2])
    xy = tm.vertices[:, :2]
    hull = xy[ConvexHull(xy).vertices]
    # На прямоугольном столе поворот на 90° не эквивалентен отражению.
    best = None
    for deg in (0, 90, *(i for i in range(1, 180) if i != 90)):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        wx, wy = np.ptp(hull @ [[c, s], [-s, c]], axis=0)
        margin = min(bed_x - wx, bed_y - wy)
        if best is None or margin > best[0]:
            best = (float(margin), deg, float(wx), float(wy))
        if deg in (0, 90) and margin >= 2 * (max(BRIMS_MM) + BRIM_GAP_MM) + max(wx, wy) * (1 / SHRINKAGE_XY - 1):
            break
    margin, angle, wx, wy = best
    fits_z = z_h <= bed_z + BED_EPS_MM
    profiles = {}
    for brim in BRIMS_MM:
        x = wx / SHRINKAGE_XY + 2 * (brim + BRIM_GAP_MM)
        y = wy / SHRINKAGE_XY + 2 * (brim + BRIM_GAP_MM)
        profiles[brim] = {
            "wx": x, "wy": y, "remaining_x": bed_x - x, "remaining_y": bed_y - y,
            "fits": fits_z and x <= bed_x + BED_EPS_MM and y <= bed_y + BED_EPS_MM,
        }
    return {
        "fits": fits_z and margin >= -BED_EPS_MM, "angle_deg": angle, "wx": wx, "wy": wy,
        "wz": z_h, "margin": margin, "brim_profiles": profiles, "hull": hull,
    }


def validate_stl(path: Path) -> dict:
    m = trimesh.load(str(path), force="mesh", process=False)
    has_nan = not np.isfinite(m.vertices).all()
    if m.is_empty or has_nan:
        raise ValueError(f"{path.name}: пустой STL или нечисловые координаты")
    m.merge_vertices()
    tm_to_man(m)
    degen = int((m.area_faces <= 1e-10).sum())
    es = np.sort(m.edges, axis=1)
    _, cnt = np.unique(es, axis=0, return_counts=True)
    return {
        "file": path.name,
        "faces": len(m.faces),
        "vol_cm3": round(float(m.volume) / 1000.0, 2),
        "extents": [round(float(x), 2) for x in m.extents],
        "zmin": float(m.bounds[0, 2]),
        "bed": optimal_bed_angle(m),
        "watertight": bool(m.is_watertight),
        "winding": bool(m.is_winding_consistent),
        "nan": has_nan,
        "degen": degen,
        "bnd": int((cnt == 1).sum()),
        "nm": int((cnt > 2).sum()),
    }


def slice_segs(mesh: trimesh.Trimesh, normal: list[float], origin: list[float]) -> np.ndarray:
    return trimesh.intersections.mesh_plane(mesh, plane_normal=normal, plane_origin=origin)


def draw_segs(ax, segs: np.ndarray, ah: int, av: int, color: str, lw: float = 1.2, ls: str = "-", alpha: float = 1.0, label: str | None = None):
    if len(segs) == 0:
        return
    lc = LineCollection(segs[:, :, [ah, av]], colors=color, linewidths=lw, linestyles=ls, alpha=alpha)
    ax.add_collection(lc)
    if label:
        ax.plot([], [], color=color, lw=max(lw, 1.5), ls=ls, label=label)


def plot_proj(ax, mesh: trimesh.Trimesh, ah: int, av: int, color: str, alpha: float = 0.35, dec: int = 3, label: str | None = None, normal_sign: int = 0):
    tris = mesh.triangles[::dec]
    view_ax = ({0, 1, 2} - {ah, av}).pop()
    norms = mesh.face_normals[::dec]
    if normal_sign > 0:
        mask = norms[:, view_ax] > 0.10
    elif normal_sign < 0:
        mask = norms[:, view_ax] < -0.10
    else:
        mask = np.abs(norms[:, view_ax]) > 0.15
    if np.any(mask):
        tris = tris[mask]
    pc = PolyCollection(tris[:, :, [ah, av]], facecolors=color, edgecolors="none", alpha=alpha)
    ax.add_collection(pc)
    if label:
        ax.plot([], [], color=color, lw=4, alpha=min(1.0, alpha + 0.3), label=label)


# ==============================================================================
# MAIN BUILD & VERIFICATION PIPELINE
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация STL PAAR15 V4 EVO → GT3.3 PRO.")
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR, help="Каталог исходных CAD PAAR15/LDX/M4")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Каталог STL и сборки GLB")
    parser.add_argument("--bushing-stl", type=Path, default=DEFAULT_BUSHING_STL, help="Путь к gt33_nose_bushing_15to12.stl")
    parser.add_argument("--media-dir", type=Path, help="Каталог для PNG")
    args = parser.parse_args()

    PAAR_DIR = args.sources_dir.resolve() / "paar15_v4" / "files"
    LDX_PATH = args.sources_dir.resolve() / "ldx_gearbox" / "LDX.stp"
    M4_STEP_PATH = args.sources_dir.resolve() / "atelier_m4" / "M4 Assemblage.step"
    BUSHING_STL_PATH = args.bushing_stl.resolve()
    OUT_DIR = args.out_dir.resolve()
    MEDIA_DIR = args.media_dir.resolve() if args.media_dir is not None else (OUT_DIR if DEV_LAYOUT else DEFAULT_MEDIA_DIR)

    for req_name, req_path in [
        ("PAAR15 V4 EVO STLs (Thingiverse #5550605)", PAAR_DIR / "upper_05.stl"),
        ("LDX.stp reference gearbox (MeowCha, GrabCAD)", LDX_PATH),
        ("M4 Assemblage.step reference magazine (Atelier de JB)", M4_STEP_PATH),
        ("GT3.3: сначала запустите generate_gt33_parts.py", BUSHING_STL_PATH),
    ]:
        if not req_path.exists():
            raise FileNotFoundError(
                f"Нет входного файла: {req_name}\nОжидался путь: {req_path}\n"
                f"Каталог исходных CAD: --sources-dir (по умолчанию: {DEFAULT_SOURCES_DIR})."
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Загрузка исходных STL PAAR15 V4 EVO ===")
    lower_src = trimesh.load(str(PAAR_DIR / "Lower_with_working_selector_detents_and_some_texturing.stl"), force="mesh")
    upper_src = trimesh.load(str(PAAR_DIR / "upper_05.stl"), force="mesh")
    sling_src = trimesh.load(str(PAAR_DIR / "sling_plate.stl"), force="mesh")
    btube_src = trimesh.load(str(PAAR_DIR / "buffer_tube_for_simplified_stock_just_fits_better.stl"), force="mesh")
    mc_src = trimesh.load(str(PAAR_DIR / "mag_catch.stl"), force="mesh")
    mb1_src = trimesh.load(str(PAAR_DIR / "mag_button1.stl"), force="mesh")
    mb2_src = trimesh.load(str(PAAR_DIR / "mag_button_2.stl"), force="mesh")

    bmount_src = trimesh.load(str(PAAR_DIR / "barrel_mount_no_supports_mod1.stl"), force="mesh")
    hg_src = trimesh.load(str(PAAR_DIR / "handguard_v2.stl"), force="mesh")
    barrel_src = trimesh.load(str(PAAR_DIR / "barrel.stl"), force="mesh")
    stock_src = trimesh.load(str(PAAR_DIR / "simplified_stock_bit.stl"), force="mesh")
    fpin_src = trimesh.load(str(PAAR_DIR / "front_pin.stl"), force="mesh")
    rpin_src = trimesh.load(str(PAAR_DIR / "rear_pin_evo.stl"), force="mesh")

    print("=== Загрузка референсов LDX.stp и M4 Assemblage ===")
    ldx_solids = b3d.import_step(str(LDX_PATH)).solids()
    fn_ldx = lambda p: [-p.Y() + LDX_DX, p.X() + LDX_DY, p.Z() + LDX_DZ]
    ldx_upper = trimesh.util.concatenate([shape_to_trimesh_mapped(ldx_solids[1], fn_ldx), shape_to_trimesh_mapped(ldx_solids[2], fn_ldx)])
    ldx_lower = trimesh.util.concatenate([shape_to_trimesh_mapped(ldx_solids[3], fn_ldx), shape_to_trimesh_mapped(ldx_solids[4], fn_ldx)])
    man_ldx_u = tm_to_man(ldx_upper)
    man_ldx_l = tm_to_man(ldx_lower)

    # Real M4 Magazine (M4[28] from M4 Assemblage.step), shifted forward -4.60 mm to match shifted magwell & hop-up!
    m4_solids = b3d.import_step(str(M4_STEP_PATH)).solids()
    fn_m4_shifted = lambda p: [p.Y() - 257.55, 201.71 - p.X() - GT33_NOSE_OFFSET_MM, p.Z() - 408.42]
    m4_mag_tm = shape_to_trimesh_mapped(m4_solids[28], fn_m4_shifted)
    man_mag = tm_to_man(m4_mag_tm)

    # Real Stage-1 nose bushing (gt33_nose_bushing_15to12.stl, H=1.20 mm, axis along Z -> rotate -90 around X into Y=[29.34..30.54])
    bushing_tm = trimesh.load(str(BUSHING_STL_PATH), force="mesh")
    bushing_tm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-90.0), [1, 0, 0]))
    # ASSUMED: размещение втулки в сборке, не результат проверки посадки.
    bb_b = bushing_tm.bounds
    bushing_tm.apply_translation([-0.5 * (bb_b[0, 0] + bb_b[1, 0]), 29.34 - bb_b[0, 1], -0.5 * (bb_b[0, 2] + bb_b[1, 2])])
    man_bushing = tm_to_man(bushing_tm)

    # ------------------------------------------------------------------
    # 1. BUILD MODIFIED LOWER (paar15_gt33_lower.stl)
    # ------------------------------------------------------------------
    print("\n=== 1. Нижняя часть корпуса ===")
    man_lower = stretch_along_neg_y(tm_to_man(lower_src), LOWER_STRETCH_Y0, LOWER_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.05)

    # Align rear pin bore + right-side head counterbore cleanly to real LDX.stp rear pin hole (Y=170.45, Z=-22.05)
    man_lower = man_lower - cyl_x_man(REAR_PIN_BORE_D / 2.0, -25.0, 25.0, REAR_PIN_Y, REAR_PIN_Z, segs=48)
    man_lower = man_lower - cyl_x_man(4.60, -17.5, -13.05, REAR_PIN_Y, REAR_PIN_Z, segs=48)

    # Replace the original stub and carry both branches of the tenon into the bulkhead.
    man_lower = man_lower - box_man(-30.0, 30.0, 198.35, 240.0, -40.0, 20.0)
    stub_cyl = cyl_y_man(LOWER_STUB_OD_MM / 2.0, STUB_Y_START, STUB_Y_END, 0.0, 0.0, segs=80)
    tenon_body = box_man(-TENON_HALF_X, TENON_HALF_X, STUB_Y_START, TENON_Y_END, TENON_Z_BOTTOM, 0.0)
    bulkhead_tie = box_man(-14.0, 14.0, STUB_Y_START, 198.30, TENON_Z_BOTTOM, 0.0)
    man_lower = man_lower + stub_cyl + tenon_body + bulkhead_tie

    # Cut Ø19.0 mm QSC through-bore, central M5 cross-bolt hole, and T238 rear wiring tunnel
    man_lower = man_lower - cyl_y_man(QSC_BORE_DIAMETER_MM / 2.0, 193.90, 225.0, 0.0, 0.0, segs=80)
    bolt_bore = cyl_x_man(BOLT_CLEARANCE_D / 2, -CHEEK_HALF_X - 1, CHEEK_HALF_X + 1, BOLT_Y, BOLT_Z)
    man_lower = man_lower - bolt_bore
    man_lower = man_lower - box_man(-WIRE_HALF_X, WIRE_HALF_X, 184.0, 225.0, WIRE_Z_BOT, WIRE_Z_TOP)

    # ------------------------------------------------------------------
    # 2. BUILD MODIFIED UPPER (paar15_gt33_upper.stl)
    # ------------------------------------------------------------------
    print("=== 2. Верхняя часть корпуса ===")
    man_upper_src = tm_to_man(upper_src)
    man_upper = stretch_along_neg_y(man_upper_src, UPPER_STRETCH_Y0, UPPER_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.15)

    # Restore exact 10.000 mm Picatinny pitch across the stretched seam (eliminates the 14.60 mm gap at Y=95 for DMR optics!):
    # Extract the exact native PAAR15 dovetail profile from untouched tooth #11 (Y in [100.5, 103.5], Z in [29.40, 33.50]),
    # extrude it across the entire front upper rail Y=[-17.60, 101.00], then recut exact 5.30 mm slots at 10.000 mm pitch!
    tooth_sample = man_upper_src ^ box_man(-12.0, 12.0, 100.50, 103.50, 29.40, 33.50)
    _require_solid(tooth_sample, "Сечение зуба планки")
    rail_y0, rail_y1 = -13.00 - GT33_NOSE_OFFSET_MM, 101.00
    rail_bar = tooth_sample.translate([0.0, -100.50, 0.0]).scale([1.0, (rail_y1 - rail_y0) / 3.00, 1.0]).translate([0.0, rail_y0, 0.0])
    # Trim any old misaligned teeth above slot floor (Z=29.85) on Y=[-17.60, 99.437] and fuse continuous dovetail bar
    man_upper = (man_upper - box_man(-12.0, 12.0, rail_y0 - 0.1, 99.437, 29.85, 34.0)) + rail_bar
    # Cut 11 crisp 5.300 mm Picatinny slots stepping forward by exact 10.000 mm from untouched tooth #11 (Y=99.437..104.137)
    for k in range(11):
        slot_y1 = 99.437 - 10.000 * k
        slot_y0 = slot_y1 - 5.300
        man_upper = man_upper - box_man(-12.5, 12.5, slot_y0, slot_y1, 29.85, 34.0)

    man_upper = relieve_rear_seam(man_upper, man_lower)
    slide_gauge = ldx_lug_sweep(man_ldx_u)
    d = LDX_LUG_CLEARANCE_MM
    man_upper -= slide_gauge.minkowski_sum(box_man(-d, d, -d, d, -d, d))

    # ------------------------------------------------------------------
    # 3. BUILD ELONGATED MAG CATCH (paar15_gt33_mag_catch.stl)
    # ------------------------------------------------------------------
    print("=== 3. Защёлка магазина ===")
    man_mc_stl = stretch_along_neg_y(tm_to_man(mc_src), MAG_CATCH_STRETCH_Y0, MAG_CATCH_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.10)
    # Assemble into PAAR15 coordinates: Ry(+90 deg) + MC_ASM_OFFSET
    man_mc_asm = man_mc_stl.rotate([0.0, 90.0, 0.0]).translate(list(MC_ASM_OFFSET))
    # Only the tooth reaches the pocket. Keep the stem, ramp and button registration.
    man_mc_asm = man_mc_asm - box_man(0, CATCH_TIP_X_MM, 50, 60, -40, -30)
    man_mc_stl = man_mc_asm.translate([-v for v in MC_ASM_OFFSET]).rotate([0.0, -90.0, 0.0])
    man_mc_pressed = man_mc_asm.translate([MAG_RELEASE_STROKE_MM, 0.0, 0.0])

    # Assemble stock right-side mag_button1 cleanly into right oval hole:
    # Ry(-90): Z_stl=+8 (finger paddle + M3 CSK) faces OUTWARD (-X), Z_stl=-2 (6x6 stem socket) faces INWARD (+X)!
    mb1_asm = mb1_src.copy()
    mb1_asm.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-90.0), [0, 1, 0]))
    # Socket center in STL was (X_stl=48.25, Y_stl=119.15) -> after Ry(-90): (Y=119.15, Z=+48.25)
    # Seat button at X=[-21.20, -11.20]: paddle sits cleanly outside Lower outer wall (X=-15.0),
    # 6x6 socket engages mag_catch stem (X_min=-14.0), and stays 2.20 mm clear of LDX_Lower (-9.0)!
    bb1 = mb1_asm.bounds
    mb1_asm.apply_translation([-21.20 - bb1[0, 0], 83.85 - 119.15, -35.35 - 48.25])
    man_mb1_asm = tm_to_man(mb1_asm)
    man_mb1_pressed = man_mb1_asm.translate([MAG_RELEASE_STROKE_MM, 0.0, 0.0])

    # ------------------------------------------------------------------
    # 4. BUILD MODIFIED SLING PLATE & BUFFER TUBE QSC
    # ------------------------------------------------------------------
    print("=== 4. Антабка и труба приклада ===")
    man_sling = tm_to_man(sling_src)
    man_sling = man_sling - cyl_y_man(SOCKET_ID_MM / 2.0, 196.0, 204.0, 0.0, 0.0, segs=80)
    man_sling = man_sling - box_man(-(TENON_HALF_X + 0.25), TENON_HALF_X + 0.25, 196.0, 204.0, TENON_Z_BOTTOM - 0.25, 0.0)
    man_sling = man_sling - box_man(-(WIRE_HALF_X + 0.25), WIRE_HALF_X + 0.25, 196.0, 204.0, WIRE_Z_BOT - 0.25, WIRE_Z_TOP + 0.25)

    man_btube = tm_to_man(btube_src) - box_man(-30, 30, 200, COLLAR_Y0, -40, 25)
    # Continuous pads up to the shoulder. Keep all counterbores out of the load path.
    man_btube += cyl_y_man(18.70, COLLAR_Y0, COLLAR_Y1, segs=80)
    man_btube += box_man(-CHEEK_HALF_X, CHEEK_HALF_X, COLLAR_Y0, COLLAR_Y1, -30, -8)

    # Tie the two sides of the adjustment holes into the collar from inside.
    # XZ profile: the open central strip preserves the stock catch and cable route.
    rib = manifold3d.CrossSection([[(5, -27.5), (5.9, -27.5), (9, -23), (9, -18), (5, -18)]])
    tube_end = man_btube.bounding_box()[4]
    ribs = (rib + rib.mirror([1, 0])).extrude(tube_end - COLLAR_Y1 + 1)
    man_btube += ribs.rotate([90, 0, 0]).translate([0, tube_end, 0])
    man_btube -= cyl_y_man(SOCKET_ID_MM / 2, 200, COLLAR_Y1, segs=80)
    man_btube -= box_man(-TENON_HALF_X - 0.25, TENON_HALF_X + 0.25, 200, COLLAR_Y1, TENON_Z_BOTTOM - 0.25, 0)
    man_btube -= cyl_y_man(QSC_BORE_DIAMETER_MM / 2, 220, 235, segs=80)
    man_btube -= box_man(-WIRE_HALF_X - 0.25, WIRE_HALF_X + 0.25, 200, 230, WIRE_Z_BOT - 0.25, WIRE_Z_TOP + 0.25)
    man_btube -= bolt_bore

    # ------------------------------------------------------------------
    # 5. Выбранные пары CAD. Не проверяются кинематика, нагрузки и физические посадки.
    # ------------------------------------------------------------------
    print(f"\nCALCULATED: объёмы пересечений сеток. Порог {OVERLAP_TOL_MM3:g} мм³, не допуск на посадку.")
    print("ASSUMED: совмещение PAAR15, LDX и магазина, положение втулки и геометрия хопа.")
    all_pass = True

    def check_overlap(name, ma, mb):
        nonlocal all_pass
        volume, bb = intersect_vol_bb(ma, mb)
        all_pass &= volume <= OVERLAP_TOL_MM3
        detail = "пусто" if bb is None else f"bbox={np.round(bb, 3).tolist()}"
        print(f"  {name}: {volume:.7g} мм³ [{_overlap_status(volume)}] {detail}")
        return volume

    bmount_shifted = bmount_src.copy(); bmount_shifted.apply_translation([0.0, -GT33_NOSE_OFFSET_MM, 0.0])
    hg_shifted = hg_src.copy(); hg_shifted.apply_translation([0.0, -GT33_NOSE_OFFSET_MM, 0.0])
    barrel_shifted = barrel_src.copy(); barrel_shifted.apply_translation([0.0, -GT33_NOSE_OFFSET_MM, 0.0])
    fpin_shifted = fpin_src.copy(); fpin_shifted.apply_translation([0.0, -GT33_NOSE_OFFSET_MM, 0.0])
    rpin_aligned = rpin_src.copy(); rpin_aligned.apply_translation([0.0, REAR_PIN_Y - 170.01, REAR_PIN_Z - (-22.58)])

    man_bmount_s = tm_to_man(bmount_shifted)
    man_hg_s = tm_to_man(hg_shifted)
    man_stock = tm_to_man(stock_src)
    man_mb2 = tm_to_man(mb2_src)
    man_rot_hop = build_rotary_m4_hopup_manifold()

    # [TEST 1] QSC Cylinder Pass-Through
    qsc_gauge_d = QSC_BORE_DIAMETER_MM - 0.50
    qsc_gauge = cyl_y_man(qsc_gauge_d / 2.0, 193.80, 360.0, 0.0, 0.0, segs=64)
    print(f"\n[1] Калибр QSC Ø{qsc_gauge_d:.2f} мм, Y=193.8..360.0")
    qsc_max = max(check_overlap(f"QSC / {nm}", qsc_gauge, mp) for nm, mp in (
        ("Lower", man_lower), ("SlingPlate", man_sling), ("BufferTube", man_btube), ("LDX_Upper", man_ldx_u)
    ))

    print("\n[2] Цилиндрические калибры и проектные размеры")
    head_x = CHEEK_HALF_X + 1.0
    fastener = cyl_x_man(2.5, head_x - 50, head_x, BOLT_Y, BOLT_Z)
    # Envelope includes washers, head and nut. Check real seating separately.
    for sign in (-1, 1):
        xa, xb = sorted((sign * CHEEK_HALF_X, sign * (head_x + 5)))
        fastener += cyl_x_man(5, xa, xb, BOLT_Y, BOLT_Z)
    for name, part in (("Lower", man_lower), ("Tube", man_btube), ("QSC", qsc_gauge),
                       ("Stock", man_stock), ("Sling", man_sling)):
        check_overlap(f"M5×50 / {name}", fastener, part)
    cable = box_man(-WIRE_HALF_X, WIRE_HALF_X, 198.3, 229.9, WIRE_Z_BOT, WIRE_Z_TOP)
    for name, part in (("Lower", man_lower), ("Tube", man_btube), ("Sling", man_sling), ("M5", fastener)):
        check_overlap(f"Канал проводки / {name}", cable, part)

    print("  CALCULATED: номиналы по параметрам, не минимумы по сетке и не проверка прочности.")
    walls = {
        "Втулка": (LOWER_STUB_OD_MM - QSC_BORE_DIAMETER_MM) / 2.0,
        "Воротник": (37.40 - SOCKET_ID_MM) / 2.0,
        "BufferTube bulkhead wall (Ø30-Ø19)/2": (30.00 - QSC_BORE_DIAMETER_MM) / 2.0,
        "Tenon wall QSC bore -> M5 hole": abs(BOLT_Z) - (QSC_BORE_DIAMETER_MM / 2.0) - (BOLT_CLEARANCE_D / 2.0),
        "Tenon wall M5 hole -> wire slot": abs(WIRE_Z_TOP - BOLT_Z) - BOLT_CLEARANCE_D / 2,
        "Щека": CHEEK_HALF_X - TENON_HALF_X - 0.25,
        "Низ гнезда": 30 + TENON_Z_BOTTOM - 0.25,
        "Площадка перед шайбой": BOLT_Y - COLLAR_Y0 - 5,
        "Площадка за шайбой": COLLAR_Y1 - BOLT_Y - 5,
    }
    for wn, wv in walls.items():
        ok = (wv >= 3.00 - 1e-6)
        all_pass &= ok
        print(f"  {wn}: {wv:.2f} мм [{'≥' if ok else '<'} 3 мм]")

    m6_gauge = cyl_y_man(2.90, -48.0, 200.0, 0.0, 25.0, segs=36)
    check_overlap("Ø5.8 / Upper", m6_gauge, man_upper)
    check_overlap("Ø5.8 / Lower", m6_gauge, man_lower)

    print(f"\n[3] Защёлка и кнопка: два положения через {MAG_RELEASE_STROKE_MM:.2f} мм, не весь ход")
    stem_volume = check_overlap("Защёлка / LDX_Lower", man_mc_asm, man_ldx_l)
    check_overlap("Защёлка / Lower", man_mc_asm, man_lower)
    check_overlap("Защёлка нажата / Lower", man_mc_pressed, man_lower)
    check_overlap("Защёлка нажата / LDX_Lower", man_mc_pressed, man_ldx_l)
    check_overlap("Защёлка нажата / M4", man_mc_pressed, man_mag)
    check_overlap("Кнопка / Lower", man_mb1_asm, man_lower)
    check_overlap("Кнопка / LDX_Lower", man_mb1_asm, man_ldx_l)
    check_overlap("Кнопка нажата / Lower", man_mb1_pressed, man_lower)
    check_overlap("Кнопка нажата / LDX_Lower", man_mb1_pressed, man_ldx_l)
    check_overlap("Вторая кнопка / Lower", man_mb2, man_lower)
    latch_volume = check_overlap("Защёлка / M4 в покое", man_mc_asm, man_mag)
    mag_down = man_mag.translate([0, 0, -5])
    stop_volume, _ = intersect_vol_bb(man_mc_asm, mag_down)
    all_pass &= stop_volume > OVERLAP_TOL_MM3
    print(f"  Геометрический упор при попытке сдвига −5 мм: {stop_volume:.5g} мм³. Фиксация не испытана.")
    check_overlap("Защёлка нажата / M4 при −5 мм", man_mc_pressed, mag_down)

    print("\n[4] Штифты, калибр селектора, сечение планки")
    rpin_gauge = cyl_x_man(3.00, -20.0, 20.0, REAR_PIN_Y, REAR_PIN_Z, segs=48)  # Ø6.00 steel AR/V2 pin
    man_rpin_a = tm_to_man(rpin_aligned)                                        # real PAAR15 rear_pin_evo aligned to LDX
    man_fpin_s = tm_to_man(fpin_shifted)                                        # real PAAR15 front_pin shifted -4.60 mm
    sel_gauge = cyl_x_man(2.90, 9.5, 16.0, 145.10, -34.65, segs=48)             # Ø5.80 AEG V2 left selector hub
    hole_checks = [
        ("Rear Pin Ø6.00 vs Lower_mod", rpin_gauge, man_lower),
        ("Rear Pin Ø6.00 vs Upper_mod", rpin_gauge, man_upper),
        ("Rear Pin Ø6.00 vs LDX_Lower", rpin_gauge, man_ldx_l),
        ("Rear Pin Ø6.00 vs LDX_Upper", rpin_gauge, man_ldx_u),
        ("Rear Pin (real evo) vs Lower_mod", man_rpin_a, man_lower),
        ("Rear Pin (real evo) vs LDX_Lower", man_rpin_a, man_ldx_l),
        ("Rear Pin (real evo) vs LDX_Upper", man_rpin_a, man_ldx_u),
        ("Front Pin (real, -4.6) vs Lower_mod", man_fpin_s, man_lower),
        ("Front Pin (real, -4.6) vs Upper_mod", man_fpin_s, man_upper),
        ("Left Selector Ø5.80 vs Lower_mod", sel_gauge, man_lower),
    ]
    for hname, ma, mb in hole_checks:
        check_overlap(hname, ma, mb)

    # Verify uniform 10.00 mm Picatinny pitch across ALL 19 standard teeth on paar15_gt33_upper!
    tm_upper_chk = man_to_tm(man_upper)
    s_pic = slice_segs(tm_upper_chk, [1, 0, 0], [0.0, 0.0, 0.0])
    a_p = s_pic[:, 0, 2] - 31.50
    b_p = s_pic[:, 1, 2] - 31.50
    m_p = ((a_p <= 0) & (b_p > 0)) | ((b_p <= 0) & (a_p > 0))
    y_pic = sorted([float(v) for v in (s_pic[m_p, 0, 1] + (-a_p[m_p] / (b_p[m_p] - a_p[m_p])) * (s_pic[m_p, 1, 1] - s_pic[m_p, 0, 1]))])
    teeth = [(y_pic[i], y_pic[i + 1]) for i in range(0, len(y_pic) - 1, 2)]
    std_teeth = [t for t in teeth if t[0] >= -1.0]
    pitches = [b[0] - a[0] for a, b in zip(std_teeth, std_teeth[1:])]
    slots = [b[0] - a[1] for a, b in zip(std_teeth, std_teeth[1:])]
    ok_pic = (len(y_pic) % 2 == 0 and len(std_teeth) == 19
              and all(abs(p - 10.0) <= 0.05 for p in pitches)
              and all(abs(sl - 5.30) <= 0.05 for sl in slots))
    all_pass &= ok_pic
    print(f"  Сечение X=0, Z=31.5: зубьев {len(std_teeth)} из 19; "
          f"шаг 10 и паз 5.30 ±0.05 мм: {'в допуске' if ok_pic else 'не подтверждено'}")
    if pitches:
        print(f"  Шаг {min(pitches):.4f}…{max(pitches):.4f}, паз {min(slots):.4f}…{max(slots):.4f} мм")

    print("\n[5] Подача и выбранные пары деталей")
    coll_pairs = [
        ("Хоп / магазин", man_rot_hop, man_mag),
        ("Втулка / хоп", man_bushing, man_rot_hop),
        ("Втулка / LDX_Upper", man_bushing, man_ldx_u),
        ("Rotary_HopUp vs Upper_mod", man_rot_hop, man_upper),
        ("Rotary_HopUp vs BarrelMount(-4.6)", man_rot_hop, man_bmount_s),
        ("Rotary_HopUp vs LDX_Upper", man_rot_hop, man_ldx_u),
        ("Rotary_HopUp vs Lower_mod", man_rot_hop, man_lower),
        ("M4_Mag(-4.6) vs Lower_mod", man_mag, man_lower),
        ("M4_Mag(-4.6) vs LDX_Lower", man_mag, man_ldx_l),
        ("M4_Mag(-4.6) vs LDX_Upper", man_mag, man_ldx_u),
        ("Lower_mod vs LDX_Lower", man_lower, man_ldx_l),
        ("Lower_mod vs LDX_Upper", man_lower, man_ldx_u),
        ("Upper_mod vs LDX_Upper", man_upper, man_ldx_u),
        ("Upper_mod vs LDX_Lower", man_upper, man_ldx_l),
        ("Sling_mod vs LDX_Upper", man_sling, man_ldx_u),
        ("Tube_mod  vs LDX_Upper", man_btube, man_ldx_u),
        ("Lower_mod vs Sling_mod", man_lower, man_sling),
        ("Lower_mod vs Tube_mod", man_lower, man_btube),
        ("Sling_mod vs Tube_mod", man_sling, man_btube),
        ("Tube_mod  vs Stock_bit", man_btube, man_stock),
        ("BarrelMnt(-4.6) vs LDX_Upper", man_bmount_s, man_ldx_u),
        ("Handguard(-4.6) vs LDX_Upper", man_hg_s, man_ldx_u),
    ]
    for pname, ma, mb in coll_pairs:
        check_overlap(pname, ma, mb)

    shell_volume = check_overlap("Lower / Upper", man_lower, man_upper)
    slide_gap = slide_gauge.min_gap(man_upper, 1.0)
    all_pass &= slide_gap >= LDX_LUG_CLEARANCE_MM - BED_EPS_MM
    print(f"  Проход бокового выступа LDX: зазор {slide_gap:.4f} мм на ходе {UPPER_SLIDE_MM:g} мм")

    tm_rot_hop = man_to_tm(man_rot_hop)
    # Обе оси оцениваются независимо, в одной плоскости внутри общего диапазона Z.
    z0 = max(tm_rot_hop.bounds[0, 2], m4_mag_tm.bounds[0, 2])
    z1 = min(tm_rot_hop.bounds[1, 2], m4_mag_tm.bounds[1, 2])
    z_feed = (z0 + z1) / 2
    hop_center = _port_center(tm_rot_hop, z_feed) if z1 > z0 else None
    mag_center = _port_center(m4_mag_tm, z_feed) if z1 > z0 else None
    feed_label = "UNVERIFIED: центры\nне определены"
    if hop_center is not None and mag_center is not None:
        dx, dy = hop_center - mag_center
        feed_label = f"Срез Z={z_feed:.2f} мм\nΔX={dx:+.4f}, ΔY={dy:+.4f} мм"
        print(f"  CALCULATED: центры XY по МНК: хоп {hop_center}, магазин {mag_center} мм")
        print("  Хоп − магазин: " + feed_label.replace("\n", "; "))
    else:
        print("  UNVERIFIED: нет двух однозначных сечений каналов на общей высоте.")
    gap_hop = _gap_label(man_rot_hop, man_ldx_u)
    gap_bush = _gap_label(man_bushing, man_ldx_u)
    gap_bush_hop = _gap_label(man_bushing, man_rot_hop)
    print(f"  CALCULATED: минимальные расстояния по сеткам, мм: хоп / LDX {gap_hop}, "
          f"втулка / LDX {gap_bush}, втулка / хоп {gap_bush_hop}")
    print("  UNVERIFIED: соосность, контакт, фиксация магазина и подача шаров.")

    print(f"\n[6] STL на отдельных столах {FB6_SAFE_X:g} × {FB6_SAFE_Y:g} × {FB6_SAFE_Z:g} мм")
    print(f"  ASSUMED: XY / {SHRINKAGE_XY}, зазор брима {BRIM_GAP_MM} мм. "
          "Полная проекция; без поддержек, юбки и ушей. Поворот в слайсере.")
    tm_lower_asm = man_to_tm(man_lower)
    tm_upper_asm = tm_upper_chk
    tm_mc_print_raw = man_to_tm(man_mc_stl)
    tm_mc_asm = man_to_tm(man_mc_asm)
    tm_sling_asm = man_to_tm(man_sling)
    tm_btube_asm = man_to_tm(man_btube)

    export_specs = [
        ("paar15_gt33_lower.stl", tm_lower_asm, (0.0, 0.0, 0.0)),
        ("paar15_gt33_upper.stl", tm_upper_asm, (180.0, 0.0, 0.0)),
        ("paar15_gt33_mag_catch.stl", tm_mc_print_raw, (0.0, -90.0, 0.0)),
        ("paar15_gt33_sling_plate_qsc.stl", tm_sling_asm, (90.0, 0.0, 0.0)),
        ("paar15_gt33_buffer_tube_qsc.stl", tm_btube_asm, (-90.0, 0.0, 0.0)),
    ]

    beds = {}
    stl_sha256 = {}
    for fname, tm_base, rot_deg in export_specs:
        tm_print = clean_for_binary_stl(orient_for_print(tm_base, rot_deg))
        tm_print.apply_translation([0.0, 0.0, -float(tm_print.bounds[0, 2])])
        out_path = OUT_DIR / fname
        tm_print.export(str(out_path))
        rep = validate_stl(out_path)
        with out_path.open("rb") as f:
            stl_sha256[fname] = hashlib.file_digest(f, "sha256").hexdigest()
        bed = beds[fname] = rep["bed"]
        mesh_ok = (rep["watertight"] and rep["winding"] and rep["degen"] == 0
                   and rep["bnd"] == 0 and rep["nm"] == 0 and abs(rep["zmin"]) <= BED_EPS_MM)
        all_pass &= mesh_ok and bed["fits"]
        print(f"  {fname} | {rep['extents']} мм | {rep['vol_cm3']:.2f} см³ | сетка: {'норма' if mesh_ok else 'ошибка'}"
              f" | STL при {bed['angle_deg']}°: {bed['wx']:.2f} × {bed['wy']:.2f} × {bed['wz']:.2f} мм"
              f" [{'в окне' if bed['fits'] else 'вне окна'}]")
        for brim, profile in bed["brim_profiles"].items():
            print(f"    Брим {brim} мм: {profile['wx']:.2f} × {profile['wy']:.2f} мм"
                  f" | остаток X/Y {profile['remaining_x']:+.2f}/{profile['remaining_y']:+.2f} мм"
                  f" [{'в окне' if profile['fits'] else 'вне окна'}]")

    # ------------------------------------------------------------------
    # 7. EXPORT COLORED 3D ASSEMBLY PREVIEW (.glb, in mm)
    # ------------------------------------------------------------------
    glb_path = OUT_DIR / "paar15_gt33_assembly_preview.glb"
    print(f"\n=== Экспорт сборки → {glb_path.name} ===")
    scene = trimesh.Scene()
    scene.metadata["stl_sha256"] = stl_sha256
    scene.metadata["mount"] = {
        "bolt_y": BOLT_Y, "bolt_z": BOLT_Z, "bore_mm": BOLT_CLEARANCE_D,
        "tenon_end_y": TENON_Y_END, "collar_end_y": COLLAR_Y1,
    }
    glb_items = [
        ("paar15_gt33_lower", tm_lower_asm, [62, 74, 89, 255]),
        ("paar15_gt33_upper", tm_upper_asm, [88, 102, 118, 255]),
        ("paar15_gt33_mag_catch", tm_mc_asm, [235, 52, 165, 255]),
        ("mag_button1_right", mb1_asm, [255, 110, 195, 255]),
        ("mag_button_2_left_ambi", mb2_src, [255, 110, 195, 255]),
        ("paar15_gt33_sling_plate_qsc", tm_sling_asm, [235, 168, 52, 255]),
        ("paar15_gt33_buffer_tube_qsc", tm_btube_asm, [204, 142, 46, 255]),
        ("barrel_mount_shifted", bmount_shifted, [112, 130, 146, 255]),
        ("handguard_v2_shifted", hg_shifted, [54, 62, 70, 255]),
        ("barrel_shifted", barrel_shifted, [40, 44, 50, 255]),
        ("simplified_stock_bit", stock_src, [68, 74, 82, 255]),
        ("front_pin_shifted", fpin_shifted, [30, 210, 185, 255]),
        ("rear_pin_aligned", rpin_aligned, [30, 210, 185, 255]),
        ("rotary_m4_hopup_ref", tm_rot_hop, [46, 204, 113, 255]),
        ("gt33_nose_bushing_15to12", bushing_tm, [250, 218, 55, 255]),
        ("m4_magazine_shifted_ref", m4_mag_tm, [44, 62, 74, 255]),
        ("ldx_gt33_upper_7075", ldx_upper, [220, 56, 56, 255]),
        ("ldx_gt33_lower_7075", ldx_lower, [52, 152, 235, 255]),
    ]
    for node_name, mesh_obj, rgba in glb_items:
        mc = mesh_obj.copy()
        mc.visual = trimesh.visual.ColorVisuals(mesh=mc, face_colors=np.tile(np.array(rgba, dtype=np.uint8), (len(mc.faces), 1)))
        scene.add_geometry(mc, node_name=node_name, geom_name=node_name)
    scene.export(str(glb_path))
    print(f"  Сохранено: {glb_path} ({glb_path.stat().st_size:,} байт)")

    # ------------------------------------------------------------------
    # 8. RENDER 6-PANEL VERIFICATION FIGURE (paar15_gt33_verify_views.png)
    # ------------------------------------------------------------------
    png_path = MEDIA_DIR / "paar15_gt33_verify_views.png"
    print(f"\n=== Сечения и расчёты → {png_path.name} ===")
    fig = plt.figure(figsize=(20, 13.5), dpi=150, facecolor="#14171c")
    gs = fig.add_gridspec(2, 3, hspace=0.24, wspace=0.19, left=0.04, right=0.98, top=0.88, bottom=0.075)

    status_str = "обязательные критерии выполнены" if all_pass else "есть ошибки обязательных проверок"
    review_str = (f"СТЫКИ   •   Lower / Upper {shell_volume:.5g} мм³"
                  f"   |   защёлка / магазин в покое {latch_volume:.5g} мм³"
                  f"   |   упор при −5 мм: {stop_volume:.4g} мм³")
    fig.suptitle("PAAR15 V4 EVO   /   GT3.3 PRO     •     Инженерный прототип Rev 2.1",
                 color="#f0f4f8", fontsize=18, fontweight="bold", y=0.985)
    fig.text(0.5, 0.944, f"CALCULATED   •   CAD и STL: {status_str}   |   порог для проверяемых пар {OVERLAP_TOL_MM3:g} мм³",
             ha="center", color="#a8d7f0" if all_pass else "#ff7676", fontsize=11)
    fig.text(0.5, 0.921, review_str, ha="center", color="#f5c060", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.029, "ASSUMED   •   Положение референсов, втулки и форма хопа.       "
             "UNVERIFIED   •   Соосность, контакт, фиксация магазина, подача и прочность. Физических испытаний сборки нет.",
             ha="center", color="#c0cad6", fontsize=10)

    def style_ax(ax, title, xl, yl):
        ax.set_facecolor("#1b2028")
        ax.set_title(title, color="#eef2f6", fontsize=10.5, fontweight="bold", pad=7)
        ax.set_xlabel(xl, color="#c0cad6", fontsize=8.5)
        ax.set_ylabel(yl, color="#c0cad6", fontsize=8.5)
        ax.tick_params(colors="#a8b4c2", labelsize=8)
        ax.grid(True, color="#2c3440", lw=0.5, ls="--", alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#3c4654")
        ax.set_aspect("equal", adjustable="box")

    # PANEL 1: Full Side Assembly (with Rotary Hop-Up, M4 Mag, Mag Catch, LDX.stp)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "1. Сборка с референсами LDX и магазина M4", "Y, мм   (перед ←   → приклад)", "Z, мм")
    plot_proj(ax1, barrel_shifted, 1, 2, "#5c6670", alpha=0.35, dec=12)
    plot_proj(ax1, hg_shifted, 1, 2, "#4f5c69", alpha=0.25, dec=7)
    plot_proj(ax1, bmount_shifted, 1, 2, "#788a9c", alpha=0.35, dec=5)
    plot_proj(ax1, m4_mag_tm, 1, 2, "#2f5f70", alpha=0.45, dec=5, label="Магазин M4")
    plot_proj(ax1, tm_upper_asm, 1, 2, "#9cb3c9", alpha=0.32, dec=5, label="Upper / Lower mod")
    plot_proj(ax1, tm_lower_asm, 1, 2, "#8098b0", alpha=0.32, dec=7)
    plot_proj(ax1, tm_sling_asm, 1, 2, "#f0a830", alpha=0.70, dec=3, label="QSC Sling + Tube")
    plot_proj(ax1, tm_btube_asm, 1, 2, "#d49438", alpha=0.38, dec=4)
    plot_proj(ax1, stock_src, 1, 2, "#626d78", alpha=0.22, dec=8)
    plot_proj(ax1, tm_rot_hop, 1, 2, "#2ecc71", alpha=0.85, dec=2, label="Rotary M4 Hop-Up")
    plot_proj(ax1, tm_mc_asm, 1, 2, "#ff3cac", alpha=0.90, dec=2, label="Защёлка")
    plot_proj(ax1, ldx_upper, 1, 2, "#e04848", alpha=0.75, dec=5, label="LDX Upper")
    plot_proj(ax1, ldx_lower, 1, 2, "#3da5f5", alpha=0.78, dec=5, label="LDX Lower")
    ax1.set_xlim(-290, 405)
    ax1.set_ylim(-220, 55)
    ax1.legend(loc="lower right", fontsize=6.8, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 2: сечения в разных плоскостях X на общей проекции YZ.
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "2. Защёлка и проушина LDX: совмещение сечений", "Y, мм", "Z, мм")
    plot_proj(ax2, tm_lower_asm, 1, 2, "#4b5a6b", alpha=0.22, dec=4)
    draw_segs(ax2, slice_segs(tm_lower_asm, [1, 0, 0], [-13.0, 0, 0]), 1, 2, "#d8e4f0", lw=2.2, label="Окно Lower (X=−13)")
    draw_segs(ax2, slice_segs(ldx_lower, [1, 0, 0], [0.0, 0, 0]), 1, 2, "#3da5f5", lw=2.4, label="Проушина LDX (X=0)")
    draw_segs(ax2, slice_segs(tm_mc_asm, [1, 0, 0], [0.0, 0, 0]), 1, 2, "#ff3cac", lw=2.4, label="Шток (X=0)")
    draw_segs(ax2, slice_segs(tm_mc_asm, [1, 0, 0], [14.0, 0, 0]), 1, 2, "#ff85cc", lw=1.2, ls="--", label="Планка (X=14)")
    draw_segs(ax2, slice_segs(m4_mag_tm, [1, 0, 0], [10.5, 0, 0]), 1, 2, "#4fd1c5", lw=1.2, ls=":", label="Магазин (X=10.5)")
    ax2.axvspan(LOWER_STRETCH_Y0 - GT33_NOSE_OFFSET_MM, LOWER_STRETCH_Y1, color="#00f5d4", alpha=0.14, label="Зона растяжения")
    ax2.annotate(f"Защёлка / LDX\nV = {stem_volume:.4g} мм³",
                 xy=(83.85, -35.55), xytext=(88, -24.5), color="#cde4f8", fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#14171c", ec="#cde4f8", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#cde4f8", lw=1.2))
    ax2.annotate(f"Защёлка / магазин\nV = {latch_volume:.4g} мм³",
                 xy=(55.2, -35.0), xytext=(45.0, -23.5), color="#ff9bcc", fontsize=7.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#14171c", ec="#ff5ca8", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color="#ff5ca8", lw=1.1))
    ax2.set_xlim(42, 108)
    ax2.set_ylim(-58, -16)
    ax2.legend(loc="lower left", fontsize=6.5, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2")

    # PANEL 3: CLOSE-UP LONGITUDINAL CUTAWAY OF FEED SYSTEM (GT3.3 Nose + Bushing + Rotary Hop-Up + M4 Mag)
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "3. Подача: условный хоп и референсы (X=0)", "Y, мм", "Z, мм")
    draw_segs(ax3, slice_segs(tm_upper_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#f2c14e", lw=1.6, label="Upper_mod (X=0)")
    draw_segs(ax3, slice_segs(tm_lower_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#9ec5e8", lw=1.6, label="Lower_mod (X=0)")
    draw_segs(ax3, slice_segs(bmount_shifted, [1, 0, 0], [0, 0, 0]), 1, 2, "#76e0b3", lw=1.4, label="Опора ствола")
    draw_segs(ax3, slice_segs(ldx_upper, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff4d4d", lw=1.9, label="LDX.stp")
    draw_segs(ax3, slice_segs(bushing_tm, [1, 0, 0], [0, 0, 0]), 1, 2, "#ffe066", lw=2.2, label="Втулка")
    draw_segs(ax3, slice_segs(tm_rot_hop, [1, 0, 0], [0, 0, 0]), 1, 2, "#2ecc71", lw=2.0, label="Хоп M4")
    draw_segs(ax3, slice_segs(m4_mag_tm, [1, 0, 0], [0, 0, 0]), 1, 2, "#4fd1c5", lw=1.6, label="Магазин M4")
    if hop_center is not None and mag_center is not None:
        ax3.axhline(z_feed, color="#2ecc71", lw=1.0, ls="--", alpha=0.8)
        ax3.annotate(feed_label, xy=(hop_center[1], z_feed), xytext=(-46, -44), color="#6ee6ac", fontsize=7.8,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#14171c", ec="#2ecc71", alpha=0.92),
                     arrowprops=dict(arrowstyle="->", color="#2ecc71", lw=1.1))
    else:
        ax3.text(-46, -44, feed_label, color="#f5c060", fontsize=8)
    ax3.text(-46, 42, f"Минимум по сеткам, мм\nХоп / LDX: {gap_hop}\nВтулка / LDX: {gap_bush}\nВтулка / хоп: {gap_bush_hop}",
             color="#ffe066", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="#14171c", ec="#ffe066", alpha=0.92))
    ax3.set_xlim(-50, 88)
    ax3.set_ylim(-62, 46)
    ax3.legend(loc="lower right", fontsize=6.4, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2")

    # PANEL 4: Full Receiver Longitudinal Section (X=0) + Rear Pin & Selector & QSC
    ax4 = fig.add_subplot(gs[1, 0])
    style_ax(ax4, "4. Продольное сечение корпуса и калибр QSC (X=0)", "Y, мм", "Z, мм")
    draw_segs(ax4, slice_segs(tm_lower_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#9ec5e8", lw=1.5, label="Lower_mod")
    draw_segs(ax4, slice_segs(tm_upper_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#f2c14e", lw=1.5, label="Upper_mod")
    draw_segs(ax4, slice_segs(tm_sling_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff9f43", lw=1.5, label="Sling_QSC")
    draw_segs(ax4, slice_segs(tm_btube_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#d68c45", lw=1.5, label="Tube_QSC")
    draw_segs(ax4, slice_segs(ldx_upper, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff4d4d", lw=1.6, label="LDX Upper")
    draw_segs(ax4, slice_segs(ldx_lower, [1, 0, 0], [0, 0, 0]), 1, 2, "#4dabf7", lw=1.6, label="LDX Lower")
    draw_segs(ax4, slice_segs(tm_rot_hop, [1, 0, 0], [0, 0, 0]), 1, 2, "#2ecc71", lw=1.5)
    ax4.axvspan(LOWER_STRETCH_Y0 - GT33_NOSE_OFFSET_MM, LOWER_STRETCH_Y1, color="#00f5d4", alpha=0.14, label="Зона растяжения")
    ax4.add_patch(Rectangle((193.8, -qsc_gauge_d / 2.0), 360.0 - 193.8, qsc_gauge_d, fc="#6ef2a8", ec="#6ef2a8", alpha=0.14, ls="--", lw=1.0, label=f"QSC Ø{qsc_gauge_d:g}: max V={qsc_max:.4g} мм³"))
    ax4.add_patch(plt.Circle((REAR_PIN_Y, REAR_PIN_Z), 3.0, fc="#00f5d4", ec="#ffffff", lw=0.8, zorder=10))
    ax4.add_patch(plt.Circle((BOLT_Y, BOLT_Z), BOLT_CLEARANCE_D / 2, fc="#ff2a85", ec="#ffffff", lw=0.8, zorder=10))
    ax4.plot([], [], "o", color="#00f5d4", mec="#ffffff", ms=5, label=f"Rear Pin Ø6.0 ({REAR_PIN_Y:.1f},{REAR_PIN_Z:.1f})")
    ax4.plot([], [], "o", color="#ff2a85", mec="#ffffff", ms=5, label="M5×50")
    ax4.set_xlim(-55, 255)
    ax4.set_ylim(-95, 44)
    ax4.legend(loc="lower left", fontsize=6.4, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 5: Rear QSC
    ax5 = fig.add_subplot(gs[1, 1])
    style_ax(ax5, f"5. Узел QSC (Y={BOLT_Y:.1f} мм) • номиналы, не минимумы", "X, мм   (гайка ←   → головка)", "Z, мм")
    draw_segs(ax5, slice_segs(tm_lower_asm, [0, 1, 0], [0, BOLT_Y, 0]), 0, 2, "#9ec5e8", lw=2.0, label="Втулка и шип")
    draw_segs(ax5, slice_segs(tm_btube_asm, [0, 1, 0], [0, BOLT_Y, 0]), 0, 2, "#d68c45", lw=2.0, label="Труба QSC")
    ax5.add_patch(plt.Circle((0, 0), qsc_gauge_d / 2.0, fc="#6ef2a8", ec="#6ef2a8", alpha=0.18, ls="--", lw=1.2, label=f"Калибр Ø{qsc_gauge_d:g}"))
    ax5.add_patch(Rectangle((head_x - 50, BOLT_Z - 2.5), 50, 5, fc="#ff2a85", ec="#ffffff", alpha=0.38, lw=0.9, label="M5×50 (схема)"))
    ax5.annotate(f"Втулка {walls['Втулка']:.1f}\nВоротник {walls['Воротник']:.1f}", xy=(9.5, 6.5), xytext=(11, 13), color="#6ef2a8", fontsize=7.6, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#6ef2a8", lw=1.0))
    ax5.annotate(f"Под гайкой\n{walls['Щека']:.2f} мм", xy=(-15, BOLT_Z), xytext=(-28, -35), color="#ffb703", fontsize=7.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ffb703", lw=1.0))
    ax5.annotate(f"Под головкой\n{walls['Щека']:.2f} мм", xy=(15, BOLT_Z), xytext=(12, -35), color="#ff5ca8", fontsize=7.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ff5ca8", lw=1.0))
    ax5.annotate(f"Канал {2*WIRE_HALF_X:g}×{WIRE_Z_TOP-WIRE_Z_BOT:g}", xy=(0, -26.5), xytext=(-8, -37), color="#ffe066", fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", color="#ffe066", lw=0.9))
    ax5.set_xlim(-31, 31)
    ax5.set_ylim(-41, 25)
    ax5.legend(loc="upper center", fontsize=6.6, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 6: Flyingbear Ghost 6 + Zohan Bed Layout (230 × 190 mm) — All 5 Modified STLs
    ax6 = fig.add_subplot(gs[1, 2])
    style_ax(ax6, f"6. Окно {FB6_SAFE_X:g}×{FB6_SAFE_Y:g} мм • контуры STL на отдельных столах", "X, мм", "Y, мм")
    ax6.add_patch(Rectangle((0, 0), FB6_SAFE_X, FB6_SAFE_Y, fc="#212832", ec="#6ef2a8", lw=1.8))
    bed_draw_specs = [
        ("paar15_gt33_upper.stl", "#f2c14e", "Upper"),
        ("paar15_gt33_lower.stl", "#5ec2ff", "Lower"),
        ("paar15_gt33_buffer_tube_qsc.stl", "#ff9f43", "Труба"),
        ("paar15_gt33_sling_plate_qsc.stl", "#76e0b3", "Антабка"),
        ("paar15_gt33_mag_catch.stl", "#ff3cac", "Защёлка"),
    ]
    for fname, col, short_lbl in bed_draw_specs:
        bed_info = beds[fname]
        ang = bed_info["angle_deg"]
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        pts = bed_info["hull"] @ [[c, s], [-s, c]]
        pts += ([FB6_SAFE_X, FB6_SAFE_Y] - pts.min(0) - pts.max(0)) / 2
        profiles = "  |  ".join(f"{brim} мм: {'в окне' if p['fits'] else 'вне окна'}"
                                 for brim, p in bed_info["brim_profiles"].items())
        ax6.fill(*pts.T, facecolor=col + "25", edgecolor=col, lw=1.6, ls="--" if "lower" in fname else "-",
                 label=f"{short_lbl} {ang}° • {bed_info['wx']:.1f}×{bed_info['wy']:.1f}  |  {profiles}")
    ax6.set_xlim(-10, FB6_SAFE_X + 10)
    ax6.set_ylim(-56, FB6_SAFE_Y + 18)
    ax6.text(FB6_SAFE_X / 2, FB6_SAFE_Y + 6, f"Сценарии: XY / {SHRINKAGE_XY} + брим с зазором {BRIM_GAP_MM:g} мм, без поддержек",
             ha="center", color="#c0cad6", fontsize=7.4)
    ax6.legend(loc="lower center", fontsize=6.9, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2")

    fig.savefig(str(png_path), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Сохранено: {png_path} ({png_path.stat().st_size:,} байт)")
    print(f"\nCAD и STL без брима: {status_str}.")
    print(review_str)
    for brim in BRIMS_MM:
        outside = [name for name, bed in beds.items() if not bed["brim_profiles"][brim]["fits"]]
        print(f"  Брим {brim} мм: вне расчётного окна — {', '.join(outside) or 'нет'}")
    print("UNVERIFIED: физическая совместимость, прочность и фактические траектории печати.")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
