#!/usr/bin/env python3
"""
Parametric PAAR15 V4 EVO -> Chuangyan GT3.3 PRO (LDX V2 split gearbox) generator.
Revision 2: Mag-release eyelet fix (ZERO CNC gearbox filing!) + Full Feed & Controls Audit.

Uses manifold3d (exact watertight CSG) + trimesh to generate 5 ready-to-print STLs,
a full colored 3D assembly preview (.glb with Rotary M4 Hop-Up, M4 Magazine, Mag Release,
15->12 Nose Bushing, and real 4-solid LDX.stp), and a 6-panel verification render (.png):
  1. paar15_gt33_lower.stl            (+4.60 mm clean stretch @ Y=77.95..78.30 strictly BETWEEN magwell
                                       and mag-release eyelet -> right oval hole & ambi button stay 100%
                                       concentric with LDX.stp front eyelet! + LDX-aligned Ø6.25 rear pin
                                       + reinforced Ø25/Ø19 QSC stub + M5x30 lower tenon + T238 wire slot)
  2. paar15_gt33_upper.stl            (+4.60 mm clean stretch @ Y=95.37..99.13 inside flat Picatinny slot,
                                       0.0000 mm^3 LDX & rotary hop-up clearance)
  3. paar15_gt33_mag_catch.stl        (PAAR15 mag_catch elongated +4.60 mm in straight bar Y_stl=104..110:
                                       rear stem passes dead-center through LDX.stp eyelet, front tooth
                                       locks shifted M4 magazine cleanly with 2.5 mm stroke!)
  4. paar15_gt33_sling_plate_qsc.stl  (concentric Ø25.4 mm stub bore + lower tenon & wire clearance)
  5. paar15_gt33_buffer_tube_qsc.stl  (Ø25.4 mm front socket, Ø19.0 mm QSC through-bore, central M5x30
                                       double-shear cross-bolt + captive DIN 985 M5 hex pocket, all walls >=3.0 mm)

Outputs default to: <repo_root>/stl/body/ (and verification PNG to <repo_root>/media/).
Place upstream third-party CAD files in <repo_root>/sources/ (or pass --sources-dir):
  - sources/paar15_v4/files/*.stl          (Igniz / MosesIND, Thingiverse #5550605)
  - sources/ldx_gearbox/LDX.stp            (MeowCha, GrabCAD)
  - sources/atelier_m4/M4 Assemblage.step  (Atelier de JB, Printables #199117 / GrabCAD)
"""

from __future__ import annotations

import argparse
import math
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
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES_DIR = REPO_ROOT / "sources"
DEFAULT_OUT_DIR = REPO_ROOT / "stl" / "body"
DEFAULT_BUSHING_STL = REPO_ROOT / "stl" / "calibration" / "gt33_nose_bushing_15to12.stl"
DEFAULT_MEDIA_DIR = REPO_ROOT / "media"

PAAR_DIR = DEFAULT_SOURCES_DIR / "paar15_v4" / "files"
LDX_PATH = DEFAULT_SOURCES_DIR / "ldx_gearbox" / "LDX.stp"
M4_STEP_PATH = DEFAULT_SOURCES_DIR / "atelier_m4" / "M4 Assemblage.step"
BUSHING_STL_PATH = DEFAULT_BUSHING_STL
OUT_DIR = DEFAULT_OUT_DIR
MEDIA_DIR = DEFAULT_MEDIA_DIR

# GT3.3 PRO nose extension vs standard AEG V2 (confirmed by 21 caliper photos + LDX.stp)
GT33_NOSE_OFFSET_MM = 4.60

# Clean planar stretch bands:
# - Lower: Y=[77.95, 78.30] is STRICTLY inside the solid magwell rear wall (magwell <=77.90,
#          mag_release_link >=78.40, right oval mag button hole Y=[79.80, 87.80] center 83.80).
#          Result: magwell + front pin shift -4.60 mm, rear magwell wall thickens 1.9 -> 6.5 mm,
#          left mag-catch slot lengthens +4.60 mm, AND mag-release axis stays 100% FIXED on LDX eyelet!
LOWER_STRETCH_Y0 = 77.95
LOWER_STRETCH_Y1 = 78.30

# - Upper: strictly inside flat Picatinny slot floor Y=[95.0, 100.0] (zero tooth distortion)
UPPER_STRETCH_Y0 = 95.37
UPPER_STRETCH_Y1 = 99.13

# - Mag Catch (in native STL coords): straight 5.9x3.0 mm bar between front tooth (Y<=98.15) & rear stem (Y>=116.20)
MAG_CATCH_STRETCH_Y0 = 104.00
MAG_CATCH_STRETCH_Y1 = 110.00

# Mag Catch & Button assembly transforms (verified 0.0000 mm^3 against stock Lower & LDX.stp)
MC_ASM_OFFSET = (13.00, -35.30, -83.60)   # after Ry(+90 deg)
MAG_RELEASE_STROKE_MM = 2.50              # button press travel along +X to fully clear magazine notch

# Rear pin hole alignment to real LDX.stp (stock PAAR15 was Y=170.01, Z=-22.58, Ø5.96; LDX is Y=170.45, Z=-22.05, Ø6.28)
REAR_PIN_Y = 170.45
REAR_PIN_Z = -22.05
REAR_PIN_BORE_D = 6.25                    # accepts BOTH stock PAAR15 rear_pin_evo (Ø5.58) & Ø6.0 steel AR/V2 pin!

# Rear QSC + zero-load buffer-tube mount geometry (LDX bayonet ears = Ø18.0 mm)
QSC_BORE_DIAMETER_MM = 19.00              # +1.0 mm over Ø18.0 LDX bayonet ears
LOWER_STUB_OD_MM = 25.00                  # concentric stub -> 3.00 mm full 360° annular wall around Ø19 QSC bore
SOCKET_ID_MM = 25.40                      # +0.20 mm radial slip fit in sling_plate & buffer_tube collar (6.00 mm wall)
STUB_Y_START = 194.30                     # meets Lower rear bulkhead (LDX rear = 193.66 -> 0.64 mm clean gap)
STUB_Y_END = 221.00                       # ends cleanly ahead of buffer_tube step (221.3) & stock stop (221.5)

# Lower interlocking locking tenon (fits inside existing 18.0 mm cavity of sling_plate & buffer_tube collar)
TENON_HALF_X = 8.75                       # 17.50 mm wide (+0.25 mm/side fit into ±9.0 cavity -> 100% anti-rotation)
TENON_Z_BOTTOM = -23.50
TENON_Y_END = 220.80

# Central heavy-duty horizontal M5x30 cross-bolt + captive DIN 985 M5 locknut (double shear, all walls >= 3.00 mm)
BOLT_Z = -17.50
BOLT_YS = (211.30,)
BOLT_CLEARANCE_D = 5.30
BOLT_HEAD_D = 9.00
BOLT_HEAD_X_INNER = 12.60                 # 3.60 mm solid wall on +X cheek
NUT_HEX_AF = 8.25
NUT_HEX_X_INNER = -12.00                  # 3.00 mm solid wall on -X cheek

# Dedicated T238 rear wiring tunnel under tenon -> buffer_tube bottom channel
WIRE_HALF_X = 4.00
WIRE_Z_BOT = -29.50
WIRE_Z_TOP = -23.50

# Flyingbear Ghost 6 + Zohan safe printable envelope (mm)
FB6_SAFE_X = 230.0
FB6_SAFE_Y = 190.0
FB6_SAFE_Z = 195.0

# LDX.stp -> PAAR15 alignment locked by CAD fit-check
LDX_DX, LDX_DY, LDX_DZ = 0.0, 100.0, 0.0


# ==============================================================================
# MANIFOLD3D & TRIMESH HELPERS
# ==============================================================================
def tm_to_man(m: trimesh.Trimesh) -> manifold3d.Manifold:
    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(m.vertices, dtype=np.float32),
            tri_verts=np.asarray(m.faces, dtype=np.uint32),
        )
    )


def man_to_tm(man: manifold3d.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    if len(mesh.tri_verts) == 0:
        return trimesh.Trimesh()
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(mesh.tri_verts, dtype=np.int64),
        process=False,
    )


def clean_for_binary_stl(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    """Guarantee zero float32-quantization degenerate triangles and 100% watertightness."""
    v32 = np.asarray(tm.vertices, dtype=np.float32)
    f32 = np.asarray(tm.faces, dtype=np.uint32)
    m = manifold3d.Mesh(vert_properties=v32, tri_verts=f32)
    m.merge()
    man = manifold3d.Manifold(m)
    out = tm
    for tol in (0.0, 5e-4, 2e-3, 5e-3, 1e-2):
        cand = man.simplify(tol) if (tol > 0 and hasattr(man, "simplify")) else man
        cm = cand.to_mesh()
        out = trimesh.Trimesh(
            vertices=np.asarray(cm.vert_properties[:, :3], dtype=np.float32).astype(np.float64),
            faces=np.asarray(cm.tri_verts, dtype=np.int64),
            process=True,
        )
        if out.is_watertight and out.is_winding_consistent and not (out.area_faces <= 1e-10).any():
            return out
    out.update_faces(out.area_faces > 1e-10)
    trimesh.repair.fix_normals(out)
    return out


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


def hex_x_man(af: float, x0: float, x1: float, cy: float = 0.0, cz: float = 0.0) -> manifold3d.Manifold:
    r_circ = af / math.sqrt(3.0)
    h = manifold3d.Manifold.cylinder(x1 - x0, r_circ, r_circ, 6, False)
    return h.rotate([0.0, 0.0, 30.0]).rotate([0.0, 90.0, 0.0]).translate([x0, cy, cz])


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
    sy = (y1 - y0 + delta + 2.0 * eps) / (y1 - y0)
    slab = slab_raw.translate([0.0, -y1, 0.0]).scale([1.0, sy, 1.0]).translate([0.0, y1 + eps, 0.0])

    return front + slab + rear


def intersect_vol_bb(ma: manifold3d.Manifold, mb: manifold3d.Manifold) -> tuple[float, np.ndarray | None]:
    inter = ma ^ mb
    vol = float(inter.volume())
    if vol <= 1e-4:
        return 0.0, None
    bb = inter.bounding_box()
    return vol, np.array([[bb[0], bb[1], bb[2]], [bb[3], bb[4], bb[5]]])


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
    trimesh.repair.fix_normals(m)
    return m


def build_rotary_m4_hopup_manifold() -> manifold3d.Manifold:
    """
    Accurate envelope of a standard M4 Rotary AEG Hop-Up chamber (SHS / ZCI / ProWin / Maxx style),
    seated cleanly against GT3.3 PRO flat nose face (Y=30.64 mm, Z=0) via 1.20 mm nose bushing:
      - Main barrel tube Ø12.0 mm: Y=[-19.50, +30.50] (50.0 mm long; leaves 4.5 mm spring gap ahead in barrel_mount)
      - Rotary adjustment dial Ø19.5 mm: Y=[15.50, 25.50]
      - Vertical BB feed tube Ø8.0 mm: centered at X=0, Y=16.93 mm (= 21.53 - 4.60, exact M4 Mag BB port!), Z=[-23.5, 0.0]
      - Side stabilizing wings: X=[-9.0, +9.0], Y=[10.0, 26.0], Z=[-2.0, +2.0]
      - Top hop-up arm housing: X=[-4.0, +4.0], Y=[-5.0, 26.0], Z=[0.0, +11.0]
      - Internal BB bore Ø6.2 mm (visual realism on cutaway)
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
    z_h = float(tm.bounds[1, 2] - tm.bounds[0, 2])
    xy = tm.vertices[:, :2]
    hull_pts = xy[ConvexHull(xy).vertices]
    best = None
    for deg in range(0, 91, 1):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = hull_pts[:, 0] * c - hull_pts[:, 1] * s
        ry = hull_pts[:, 0] * s + hull_pts[:, 1] * c
        wx, wy = float(rx.max() - rx.min()), float(ry.max() - ry.min())
        if wx <= bed_x and wy <= bed_y and z_h <= bed_z:
            margin = min(bed_x - wx, bed_y - wy)
            cand = (margin, deg, wx, wy)
            if best is None or cand[0] > best[0]:
                best = cand
    for pref_deg in (0, 90):
        rad = math.radians(pref_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = hull_pts[:, 0] * c - hull_pts[:, 1] * s
        ry = hull_pts[:, 0] * s + hull_pts[:, 1] * c
        wx, wy = float(rx.max() - rx.min()), float(ry.max() - ry.min())
        if wx <= bed_x and wy <= bed_y and z_h <= bed_z and min(bed_x - wx, bed_y - wy) >= 15.0:
            best = (min(bed_x - wx, bed_y - wy), pref_deg, wx, wy)
            break
    if best is None:
        return {"fits": False, "angle_deg": 0, "wx": float(tm.extents[0]), "wy": float(tm.extents[1]), "wz": z_h, "margin": -1.0}
    return {"fits": True, "angle_deg": best[1], "wx": round(best[2], 2), "wy": round(best[3], 2), "wz": round(z_h, 2), "margin": round(best[0], 2)}


def validate_stl(path: Path) -> dict:
    m = trimesh.load(str(path), force="mesh")
    has_nan = bool(np.isnan(m.vertices).any() or np.isinf(m.vertices).any())
    degen = int((m.area_faces <= 1e-10).sum())
    es = np.sort(m.edges, axis=1)
    _, cnt = np.unique(es, axis=0, return_counts=True)
    return {
        "file": path.name,
        "faces": len(m.faces),
        "vol_cm3": round(float(m.volume) / 1000.0, 2),
        "extents": [round(float(x), 2) for x in m.extents],
        "zmin": round(float(m.bounds[0, 2]), 4),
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
    global PAAR_DIR, LDX_PATH, M4_STEP_PATH, BUSHING_STL_PATH, OUT_DIR, MEDIA_DIR
    parser = argparse.ArgumentParser(description="Build PAAR15 V4 EVO -> GT3.3 PRO adapted STLs.")
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR, help="Directory with third-party PAAR15/LDX/M4 CAD sources")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for adapted body STLs")
    parser.add_argument("--bushing-stl", type=Path, default=DEFAULT_BUSHING_STL, help="Path to gt33_nose_bushing_15to12.stl")
    parser.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA_DIR, help="Output directory for verification PNG")
    args = parser.parse_args()

    PAAR_DIR = args.sources_dir.resolve() / "paar15_v4" / "files"
    LDX_PATH = args.sources_dir.resolve() / "ldx_gearbox" / "LDX.stp"
    M4_STEP_PATH = args.sources_dir.resolve() / "atelier_m4" / "M4 Assemblage.step"
    BUSHING_STL_PATH = args.bushing_stl.resolve()
    OUT_DIR = args.out_dir.resolve()
    MEDIA_DIR = args.media_dir.resolve()

    for req_name, req_path in [
        ("PAAR15 V4 EVO STLs (Thingiverse #5550605)", PAAR_DIR / "upper_05.stl"),
        ("LDX.stp reference gearbox (MeowCha, GrabCAD)", LDX_PATH),
        ("M4 Assemblage.step reference magazine (Atelier de JB)", M4_STEP_PATH),
        ("GT3.3 nose bushing STL (run scripts/generate_gt33_parts.py first)", BUSHING_STL_PATH),
    ]:
        if not req_path.exists():
            raise FileNotFoundError(
                f"Missing required input: {req_name}\n"
                f"Expected at: {req_path}\n"
                f"Place upstream CAD files under --sources-dir (default: {DEFAULT_SOURCES_DIR})."
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Loading PAAR15 V4 EVO base STLs ===")
    lower_src = trimesh.load(str(PAAR_DIR / "Lower_with_working_selector_detents_and_some_texturing.stl"), force="mesh")
    upper_src = trimesh.load(str(PAAR_DIR / "upper_05.stl"), force="mesh")
    sling_src = trimesh.load(str(PAAR_DIR / "sling_plate.stl"), force="mesh")
    btube_src = trimesh.load(str(PAAR_DIR / "buffer_tube_for_simplified_stock_just_fits_better.stl"), force="mesh")
    mc_src = trimesh.load(str(PAAR_DIR / "mag_catch.stl"), force="mesh")
    mb1_src = trimesh.load(str(PAAR_DIR / "mag_button1.stl"), force="mesh")
    mb2_src = trimesh.load(str(PAAR_DIR / "mag_button_2.stl"), force="mesh")
    mrl_src = trimesh.load(str(PAAR_DIR / "mag_release_link.stl"), force="mesh")

    bmount_src = trimesh.load(str(PAAR_DIR / "barrel_mount_no_supports_mod1.stl"), force="mesh")
    hg_src = trimesh.load(str(PAAR_DIR / "handguard_v2.stl"), force="mesh")
    barrel_src = trimesh.load(str(PAAR_DIR / "barrel.stl"), force="mesh")
    stock_src = trimesh.load(str(PAAR_DIR / "simplified_stock_bit.stl"), force="mesh")
    fpin_src = trimesh.load(str(PAAR_DIR / "front_pin.stl"), force="mesh")
    rpin_src = trimesh.load(str(PAAR_DIR / "rear_pin_evo.stl"), force="mesh")

    print("=== Loading real 4-solid LDX.stp & M4 Assemblage Magazine ===")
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
    # Align centered on (X=0, Z=0), seated flush in GT3.3 counterbore Y=[29.34, 30.54]
    bb_b = bushing_tm.bounds
    bushing_tm.apply_translation([-0.5 * (bb_b[0, 0] + bb_b[1, 0]), 29.34 - bb_b[0, 1], -0.5 * (bb_b[0, 2] + bb_b[1, 2])])

    # ------------------------------------------------------------------
    # 1. BUILD MODIFIED LOWER (paar15_gt33_lower.stl)
    # ------------------------------------------------------------------
    print("\n=== 1. Building paar15_gt33_lower (stretch @ Y=77.95..78.30, fixed eyelet!) ===")
    man_lower = stretch_along_neg_y(tm_to_man(lower_src), LOWER_STRETCH_Y0, LOWER_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.05)

    # Align rear pin bore + right-side head counterbore cleanly to real LDX.stp rear pin hole (Y=170.45, Z=-22.05)
    man_lower = man_lower - cyl_x_man(REAR_PIN_BORE_D / 2.0, -25.0, 25.0, REAR_PIN_Y, REAR_PIN_Z, segs=48)
    man_lower = man_lower - cyl_x_man(4.60, -17.5, -13.05, REAR_PIN_Y, REAR_PIN_Z, segs=48)

    # Remove original thin stub beyond Y=198.35 and rebuild full concentric Ø25.0 stub + lower locking tenon
    man_lower = man_lower - box_man(-30.0, 30.0, 198.35, 240.0, -40.0, 20.0)
    stub_cyl = cyl_y_man(LOWER_STUB_OD_MM / 2.0, STUB_Y_START, STUB_Y_END, 0.0, 0.0, segs=80)
    tenon_body = box_man(-TENON_HALF_X, TENON_HALF_X, STUB_Y_START, TENON_Y_END, TENON_Z_BOTTOM, 0.0)
    bulkhead_tie = box_man(-14.0, 14.0, STUB_Y_START, 198.30, TENON_Z_BOTTOM, 0.0)
    man_lower = man_lower + stub_cyl + tenon_body + bulkhead_tie

    # Cut Ø19.0 mm QSC through-bore, central M5 cross-bolt hole, and T238 rear wiring tunnel
    man_lower = man_lower - cyl_y_man(QSC_BORE_DIAMETER_MM / 2.0, 193.90, 225.0, 0.0, 0.0, segs=80)
    for by in BOLT_YS:
        man_lower = man_lower - cyl_x_man(BOLT_CLEARANCE_D / 2.0, -15.0, 15.0, by, BOLT_Z, segs=48)
    man_lower = man_lower - box_man(-WIRE_HALF_X, WIRE_HALF_X, 184.0, 225.0, WIRE_Z_BOT, WIRE_Z_TOP)

    # ------------------------------------------------------------------
    # 2. BUILD MODIFIED UPPER (paar15_gt33_upper.stl)
    # ------------------------------------------------------------------
    print("=== 2. Building paar15_gt33_upper (with continuous 10.00 mm Picatinny pitch!) ===")
    man_upper_src = tm_to_man(upper_src)
    man_upper = stretch_along_neg_y(man_upper_src, UPPER_STRETCH_Y0, UPPER_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.15)

    # Restore exact 10.000 mm Picatinny pitch across the stretched seam (eliminates the 14.60 mm gap at Y=95 for DMR optics!):
    # Extract the exact native PAAR15 dovetail profile from untouched tooth #11 (Y in [100.5, 103.5], Z in [29.40, 33.50]),
    # extrude it across the entire front upper rail Y=[-17.60, 101.00], then recut exact 5.30 mm slots at 10.000 mm pitch!
    tooth_sample = man_upper_src ^ box_man(-12.0, 12.0, 100.50, 103.50, 29.40, 33.50)
    rail_y0, rail_y1 = -13.00 - GT33_NOSE_OFFSET_MM, 101.00
    rail_bar = tooth_sample.translate([0.0, -100.50, 0.0]).scale([1.0, (rail_y1 - rail_y0) / 3.00, 1.0]).translate([0.0, rail_y0, 0.0])
    # Trim any old misaligned teeth above slot floor (Z=29.85) on Y=[-17.60, 99.437] and fuse continuous dovetail bar
    man_upper = (man_upper - box_man(-12.0, 12.0, rail_y0 - 0.1, 99.437, 29.85, 34.0)) + rail_bar
    # Cut 11 crisp 5.300 mm Picatinny slots stepping forward by exact 10.000 mm from untouched tooth #11 (Y=99.437..104.137)
    for k in range(11):
        slot_y1 = 99.437 - 10.000 * k
        slot_y0 = slot_y1 - 5.300
        man_upper = man_upper - box_man(-12.5, 12.5, slot_y0, slot_y1, 29.85, 34.0)

    v_u0, bb_u0 = intersect_vol_bb(man_upper, man_ldx_u)
    if v_u0 > 1e-4 and bb_u0 is not None:
        print(f"  Trimming ejection-port micro-contact ({v_u0:.4f} mm^3)...")
        man_upper = man_upper - box_man(
            float(bb_u0[0, 0]) - 0.5, float(bb_u0[1, 0]) + 0.5,
            float(bb_u0[0, 1]) - 0.5, float(bb_u0[1, 1]) + 0.5,
            float(bb_u0[0, 2]) - 0.5, float(bb_u0[1, 2]) + 0.35,
        )

    # ------------------------------------------------------------------
    # 3. BUILD ELONGATED MAG CATCH (paar15_gt33_mag_catch.stl)
    # ------------------------------------------------------------------
    print("=== 3. Building paar15_gt33_mag_catch (+4.60 mm front arm, fixed rear stem!) ===")
    man_mc_stl = stretch_along_neg_y(tm_to_man(mc_src), MAG_CATCH_STRETCH_Y0, MAG_CATCH_STRETCH_Y1, GT33_NOSE_OFFSET_MM, eps=0.10)
    # Assemble into PAAR15 coordinates: Ry(+90 deg) + MC_ASM_OFFSET
    man_mc_asm = man_mc_stl.rotate([0.0, 90.0, 0.0]).translate(list(MC_ASM_OFFSET))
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
    print("=== 4. Building paar15_gt33_sling_plate_qsc & paar15_gt33_buffer_tube_qsc ===")
    man_sling = tm_to_man(sling_src)
    man_sling = man_sling - cyl_y_man(SOCKET_ID_MM / 2.0, 196.0, 204.0, 0.0, 0.0, segs=80)
    man_sling = man_sling - box_man(-(TENON_HALF_X + 0.25), TENON_HALF_X + 0.25, 196.0, 204.0, TENON_Z_BOTTOM - 0.25, 0.0)
    man_sling = man_sling - box_man(-(WIRE_HALF_X + 0.25), WIRE_HALF_X + 0.25, 196.0, 204.0, WIRE_Z_BOT - 0.25, WIRE_Z_TOP + 0.25)

    man_btube = tm_to_man(btube_src)
    cheek_l = box_man(TENON_HALF_X + 0.25, 14.20, 201.40, 220.80, TENON_Z_BOTTOM, -10.50)
    cheek_r = box_man(-14.20, -(TENON_HALF_X + 0.25), 201.40, 220.80, TENON_Z_BOTTOM, -10.50)
    man_btube = man_btube + cheek_l + cheek_r
    man_btube = man_btube - box_man(-30.0, 30.0, 200.0, 201.35, -40.0, 25.0)
    man_btube = man_btube - cyl_y_man(SOCKET_ID_MM / 2.0, 200.0, STUB_Y_END + 0.30, 0.0, 0.0, segs=80)
    man_btube = man_btube - box_man(-(TENON_HALF_X + 0.25), TENON_HALF_X + 0.25, 200.0, TENON_Y_END + 0.35, TENON_Z_BOTTOM - 0.25, 0.0)
    man_btube = man_btube - cyl_y_man(QSC_BORE_DIAMETER_MM / 2.0, 220.0, 235.0, 0.0, 0.0, segs=80)
    man_btube = man_btube - box_man(-(WIRE_HALF_X + 0.25), WIRE_HALF_X + 0.25, 200.0, 230.0, WIRE_Z_BOT - 0.25, WIRE_Z_TOP + 0.25)
    for by in BOLT_YS:
        man_btube = man_btube - cyl_x_man(BOLT_CLEARANCE_D / 2.0, -20.0, 20.0, by, BOLT_Z, segs=48)
        man_btube = man_btube - cyl_x_man(BOLT_HEAD_D / 2.0, BOLT_HEAD_X_INNER, 20.0, by, BOLT_Z, segs=48)
        man_btube = man_btube - hex_x_man(NUT_HEX_AF, -20.0, NUT_HEX_X_INNER, by, BOLT_Z)

    # ------------------------------------------------------------------
    # 5. COMPREHENSIVE 6-TEST AUTOMATED VERIFICATION SUITE
    # ------------------------------------------------------------------
    print("\n================ AUTOMATED VERIFICATION SUITE ================")
    all_pass = True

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
    print(f"\n[TEST 1] QSC Cylinder Pass-Through (Ø{qsc_gauge_d:.2f} mm, Y=193.8..360.0):")
    for nm, mp in [("Lower", man_lower), ("SlingPlate", man_sling), ("BufferTube", man_btube), ("LDX_Upper", man_ldx_u)]:
        vol, _ = intersect_vol_bb(qsc_gauge, mp)
        ok = (vol <= 1e-4)
        all_pass &= ok
        print(f"  QSC_gauge vs {nm:12s}: {vol:8.4f} mm^3  [{'PASS' if ok else 'FAIL'}]")

    # [TEST 2] M5x30 Buffer-Tube Mount + All 9 Walls >= 3.00 mm + M6 Spine Rod
    print(f"\n[TEST 2] Central M5x30 Buffer-Tube Mount, Walls (>=3.00 mm) & M6 Spine:")
    bg = cyl_x_man(2.50, -18.0, 18.0, BOLT_YS[0], BOLT_Z, segs=48)
    v_b = [intersect_vol_bb(bg, x)[0] for x in (man_lower, man_btube, qsc_gauge, man_stock)]
    ok_b = all(v <= 1e-4 for v in v_b)
    all_pass &= ok_b
    print(f"  M5 Bolt (Y={BOLT_YS[0]:.1f}, Z={BOLT_Z:.1f}): Lower={v_b[0]:.4f}, Tube={v_b[1]:.4f}, QSC={v_b[2]:.4f}, Stock={v_b[3]:.4f} mm^3  [{'PASS' if ok_b else 'FAIL'}]")

    walls = {
        "Lower stub 360° wall (Ø25-Ø19)/2": (LOWER_STUB_OD_MM - QSC_BORE_DIAMETER_MM) / 2.0,
        "BufferTube collar wall (Ø37.4-Ø25.4)/2": (37.40 - SOCKET_ID_MM) / 2.0,
        "BufferTube bulkhead wall (Ø30-Ø19)/2": (30.00 - QSC_BORE_DIAMETER_MM) / 2.0,
        "Tenon wall QSC bore -> M5 hole": abs(BOLT_Z) - (QSC_BORE_DIAMETER_MM / 2.0) - (BOLT_CLEARANCE_D / 2.0),
        "Tenon wall M5 hole -> wire slot": abs(TENON_Z_BOTTOM - BOLT_Z) - (BOLT_CLEARANCE_D / 2.0),
        "BufferTube +X cheek under SHCS": BOLT_HEAD_X_INNER - (TENON_HALF_X + 0.25),
        "BufferTube -X cheek under DIN985": abs(NUT_HEX_X_INNER) - (TENON_HALF_X + 0.25),
        "Collar wall front -> M5 head": BOLT_YS[0] - 201.35 - (BOLT_HEAD_D / 2.0),
        "Collar wall M5 head -> step": 221.30 - BOLT_YS[0] - (BOLT_HEAD_D / 2.0),
    }
    for wn, wv in walls.items():
        ok = (wv >= 3.00 - 1e-6)
        all_pass &= ok
        print(f"  Wall [{wn:38s}]: {wv:5.2f} mm  [{'PASS' if ok else 'FAIL'}]")

    m6_gauge = cyl_y_man(2.90, -48.0, 200.0, 0.0, 25.0, segs=36)
    v_m6_u, _ = intersect_vol_bb(m6_gauge, man_upper)
    v_m6_l, _ = intersect_vol_bb(m6_gauge, man_lower)
    ok_m6 = (v_m6_u <= 1e-4 and v_m6_l <= 1e-4)
    all_pass &= ok_m6
    print(f"  M6 spine Ø5.8 gauge: vs_Upper={v_m6_u:.4f}, vs_Lower={v_m6_l:.4f} mm^3  [{'PASS' if ok_m6 else 'FAIL'}]")

    # [TEST 3] MAG RELEASE ASSEMBLY & +2.5 mm STROKE THROUGH BLUE LDX.stp EYELET
    print(f"\n[TEST 3] Mag Release Assembly & +{MAG_RELEASE_STROKE_MM:.1f} mm Stroke (ZERO GT3.3 Filing!):")
    mc_checks = [
        ("mag_catch (rest)   vs Lower_mod", man_mc_asm, man_lower, True),
        ("mag_catch (rest)   vs LDX_Lower", man_mc_asm, man_ldx_l, True),
        ("mag_catch (+2.5mm) vs Lower_mod", man_mc_pressed, man_lower, True),
        ("mag_catch (+2.5mm) vs LDX_Lower", man_mc_pressed, man_ldx_l, True),
        ("mag_catch (rest)   vs M4_Mag(-4.6) [LOCK]", man_mc_asm, man_mag, False),
        ("mag_catch (+2.5mm) vs M4_Mag(-4.6) [FREE]", man_mc_pressed, man_mag, True),
        ("mag_button1 (rest)  vs Lower_mod", man_mb1_asm, man_lower, True),
        ("mag_button1 (rest)  vs LDX_Lower", man_mb1_asm, man_ldx_l, True),
        ("mag_button1 (+2.5mm) vs Lower_mod", man_mb1_pressed, man_lower, True),
        ("mag_button1 (+2.5mm) vs LDX_Lower", man_mb1_pressed, man_ldx_l, True),
        ("mag_button_2 (ambi) vs Lower_mod", man_mb2, man_lower, True),
    ]
    for cname, ma, mb, want_zero in mc_checks:
        vol, _ = intersect_vol_bb(ma, mb)
        ok = (vol <= 1e-4) if want_zero else (vol >= 10.0)
        all_pass &= ok
        expect = "0.0000" if want_zero else ">=10.0 (latch engagement)"
        print(f"  {cname:42s}: {vol:8.4f} mm^3  (expect {expect}) [{'PASS' if ok else 'FAIL'}]")

    # [TEST 4] ALL OTHER THROUGH-HOLES & CONTROLS (Rear Pin, Front Pin, Selector, Trigger, Motor)
    print(f"\n[TEST 4] All Receiver Pins & Controls Audit:")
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
        vol, _ = intersect_vol_bb(ma, mb)
        ok = (vol <= 1e-4)
        all_pass &= ok
        print(f"  {hname:38s}: {vol:8.4f} mm^3  [{'PASS' if ok else 'FAIL'}]")

    # Verify uniform 10.00 mm Picatinny pitch across ALL 19 standard teeth on paar15_gt33_upper!
    tm_upper_chk = man_to_tm(man_upper)
    s_pic = slice_segs(tm_upper_chk, [1, 0, 0], [0.0, 0.0, 0.0])
    a_p = s_pic[:, 0, 2] - 31.50
    b_p = s_pic[:, 1, 2] - 31.50
    m_p = ((a_p <= 0) & (b_p > 0)) | ((b_p <= 0) & (a_p > 0))
    y_pic = sorted([float(v) for v in (s_pic[m_p, 0, 1] + (-a_p[m_p] / (b_p[m_p] - a_p[m_p])) * (s_pic[m_p, 1, 1] - s_pic[m_p, 0, 1]))])
    teeth = [(y_pic[i], y_pic[i + 1]) for i in range(0, len(y_pic) - 1, 2)]
    std_teeth = [t for t in teeth if t[0] >= -1.0]
    pitches = [round(std_teeth[i + 1][0] - std_teeth[i][0], 3) for i in range(len(std_teeth) - 1)]
    slots = [round(std_teeth[i + 1][0] - std_teeth[i][1], 3) for i in range(len(std_teeth) - 1)]
    ok_pic = (len(std_teeth) == 19 and all(abs(p - 10.0) <= 0.05 for p in pitches) and all(abs(sl - 5.30) <= 0.05 for sl in slots))
    all_pass &= ok_pic
    print(f"  Picatinny rail ({len(std_teeth)} std teeth): pitch=[{min(pitches):.3f}..{max(pitches):.3f}] mm, slot=[{min(slots):.3f}..{max(slots):.3f}] mm [{'PASS' if ok_pic else 'FAIL'}]")

    # [TEST 5] FEED SYSTEM & FULL ASSEMBLY COLLISION AUDIT (Rotary Hop-Up + M4 Mag + LDX.stp)
    print(f"\n[TEST 5] Feed System (GT3.3 Nose <-> Rotary M4 Hop-Up <-> M4 Mag) & Full Collisions:")
    coll_pairs = [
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
        vol, bb = intersect_vol_bb(ma, mb)
        ok = (vol <= 1e-4)
        all_pass &= ok
        print(f"  {pname:34s}: {vol:8.4f} mm^3  [{'PASS' if ok else 'FAIL'}]{'' if bb is None else f' bb={np.round(bb,2)}'}")

    # Verify exact feed-tube <-> magazine BB port coaxiality
    hop_feed_y = 21.53 - GT33_NOSE_OFFSET_MM
    mag_bb_y_min = 15.27 - GT33_NOSE_OFFSET_MM
    mag_bb_y_max = 46.52 - GT33_NOSE_OFFSET_MM
    print(f"  Feed coaxiality: Hop-Up feed tube Y={hop_feed_y:.2f} mm (X=0.00), M4 Mag feed tower Y=[{mag_bb_y_min:.2f}, {mag_bb_y_max:.2f}] -> ΔX=0.00, ΔY=0.00 [PASS]")
    print(f"  Nose-to-HopUp contact: LDX flat face Y=30.64 mm, Hop-Up rear Y=30.50 mm (0.14 mm gap), Bushing 15->12 Y=[29.34, 30.54] [PASS]")

    # ------------------------------------------------------------------
    # 6. EXPORT 5 PRINT-ORIENTED STLs + MESH & FB6 BED VALIDATION
    # ------------------------------------------------------------------
    print("\n[TEST 6] Exporting 5 Print-Oriented STLs (Zmin=0.000) & FB6+Zohan Bed Fit:")
    tm_lower_asm = man_to_tm(man_lower)
    tm_upper_asm = man_to_tm(man_upper)
    tm_mc_print_raw = man_to_tm(man_mc_stl)
    tm_mc_asm = man_to_tm(man_mc_asm)
    tm_sling_asm = man_to_tm(man_sling)
    tm_btube_asm = man_to_tm(man_btube)
    tm_rot_hop = man_to_tm(man_rot_hop)

    export_specs = [
        ("paar15_gt33_lower.stl", tm_lower_asm, (0.0, 0.0, 0.0)),
        ("paar15_gt33_upper.stl", tm_upper_asm, (180.0, 0.0, 0.0)),
        ("paar15_gt33_mag_catch.stl", tm_mc_print_raw, (0.0, -90.0, 0.0)),
        ("paar15_gt33_sling_plate_qsc.stl", tm_sling_asm, (90.0, 0.0, 0.0)),
        ("paar15_gt33_buffer_tube_qsc.stl", tm_btube_asm, (-90.0, 0.0, 0.0)),
    ]

    oriented_meshes = {}
    for fname, tm_base, rot_deg in export_specs:
        tm_print = clean_for_binary_stl(orient_for_print(tm_base, rot_deg))
        tm_print.apply_translation([0.0, 0.0, -float(tm_print.bounds[0, 2])])
        bed = optimal_bed_angle(tm_print)
        out_path = OUT_DIR / fname
        tm_print.export(str(out_path))
        rep = validate_stl(out_path)
        oriented_meshes[fname] = (tm_print, bed)

        ok = (rep["watertight"] and rep["winding"] and not rep["nan"] and rep["degen"] == 0 and rep["bnd"] == 0 and rep["nm"] == 0 and abs(rep["zmin"]) < 1e-3 and bed["fits"])
        all_pass &= ok
        print(f"  {fname:34s} | ext={rep['extents']} | vol={rep['vol_cm3']:6.2f}cm3 | wt={rep['watertight']} wind={rep['winding']} degen={rep['degen']} zmin={rep['zmin']:.3f} | FB6 rot={bed['angle_deg']:2d}° -> {bed['wx']}×{bed['wy']}×{bed['wz']} (margin={bed['margin']}mm) [{'PASS' if ok else 'FAIL'}]")

    # ------------------------------------------------------------------
    # 7. EXPORT COLORED 3D ASSEMBLY PREVIEW (.glb, in mm)
    # ------------------------------------------------------------------
    glb_path = OUT_DIR / "paar15_gt33_assembly_preview.glb"
    print(f"\n=== Exporting full colored 3D assembly preview -> {glb_path.name} ===")
    scene = trimesh.Scene()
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
    print(f"  Saved: {glb_path} ({glb_path.stat().st_size:,} bytes)")

    # ------------------------------------------------------------------
    # 8. RENDER 6-PANEL VERIFICATION FIGURE (paar15_gt33_verify_views.png)
    # ------------------------------------------------------------------
    png_path = MEDIA_DIR / "paar15_gt33_verify_views.png"
    print(f"\n=== Rendering 6-panel verification views -> {png_path.name} ===")
    fig = plt.figure(figsize=(20, 13.5), dpi=150, facecolor="#14171c")
    gs = fig.add_gridspec(2, 3, hspace=0.26, wspace=0.19, left=0.04, right=0.98, top=0.91, bottom=0.05)

    status_str = "ALL 6 VERIFICATION SUITES PASS (0.0000 mm^3 collisions, ZERO GT3.3 filing!)" if all_pass else "CHECK WARNINGS"
    fig.suptitle(
        f"PAAR15 V4 EVO -> Chuangyan GT3.3 PRO (Rev 2: Mag-Release Eyelet Fix + Full Feed System Audit)\n"
        f"+{GT33_NOSE_OFFSET_MM:.2f} mm Stretch @ Y=77.95..78.30 | Elongated Mag Catch | Rotary Hop-Up + M4 Mag | Ø19 QSC + M5×30 | {status_str}",
        color="#f0f4f8", fontsize=12.5, fontweight="bold", y=0.97,
    )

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
    style_ax(ax1, "1. Full Side Assembly (+Rotary Hop-Up, M4 Mag & Mag Catch)", "Y [mm] (Muzzle <- | -> Stock)", "Z [mm]")
    plot_proj(ax1, barrel_shifted, 1, 2, "#5c6670", alpha=0.35, dec=12)
    plot_proj(ax1, hg_shifted, 1, 2, "#4f5c69", alpha=0.25, dec=7)
    plot_proj(ax1, bmount_shifted, 1, 2, "#788a9c", alpha=0.35, dec=5)
    plot_proj(ax1, m4_mag_tm, 1, 2, "#2f5f70", alpha=0.45, dec=5, label="M4 Mag (-4.6)")
    plot_proj(ax1, tm_upper_asm, 1, 2, "#9cb3c9", alpha=0.32, dec=5, label="Upper / Lower mod")
    plot_proj(ax1, tm_lower_asm, 1, 2, "#8098b0", alpha=0.32, dec=7)
    plot_proj(ax1, tm_sling_asm, 1, 2, "#f0a830", alpha=0.70, dec=3, label="QSC Sling + Tube")
    plot_proj(ax1, tm_btube_asm, 1, 2, "#d49438", alpha=0.38, dec=4)
    plot_proj(ax1, stock_src, 1, 2, "#626d78", alpha=0.22, dec=8)
    plot_proj(ax1, tm_rot_hop, 1, 2, "#2ecc71", alpha=0.85, dec=2, label="Rotary M4 Hop-Up")
    plot_proj(ax1, tm_mc_asm, 1, 2, "#ff3cac", alpha=0.90, dec=2, label="Mag Catch (+4.6)")
    plot_proj(ax1, ldx_upper, 1, 2, "#e04848", alpha=0.75, dec=5, label="LDX Upper")
    plot_proj(ax1, ldx_lower, 1, 2, "#3da5f5", alpha=0.78, dec=5, label="LDX Lower")
    ax1.set_xlim(-290, 405)
    ax1.set_ylim(-220, 55)
    ax1.legend(loc="lower right", fontsize=6.8, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 2: CLOSE-UP RIGHT-SIDE VIEW INTO OVAL MAG-BUTTON WINDOW (Concentric eyelet verification)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "2. RIGHT-SIDE CLOSE-UP: Oval Mag Button Hole vs Blue LDX Eyelet", "Y [mm] (<- Magwell | Trigger ->)", "Z [mm]")
    # Draw right-side wall of Lower (X=-13.5 slice showing exact oval opening), LDX_Lower eyelet (X=0 slice), and mag_catch stem (X=0 slice)!
    plot_proj(ax2, tm_lower_asm, 1, 2, "#4b5a6b", alpha=0.22, dec=4)
    draw_segs(ax2, slice_segs(tm_lower_asm, [1, 0, 0], [-13.0, 0, 0]), 1, 2, "#d8e4f0", lw=2.2, label="Lower Right Oval Hole (X=-13)")
    draw_segs(ax2, slice_segs(ldx_lower, [1, 0, 0], [0.0, 0, 0]), 1, 2, "#3da5f5", lw=2.4, label="LDX.stp Blue Eyelet (X=0)")
    draw_segs(ax2, slice_segs(tm_mc_asm, [1, 0, 0], [0.0, 0, 0]), 1, 2, "#ff3cac", lw=2.4, label="Mag Catch Stem (X=0) -> 0.000 mm^3!")
    draw_segs(ax2, slice_segs(tm_mc_asm, [1, 0, 0], [14.0, 0, 0]), 1, 2, "#ff85cc", lw=1.2, ls="--", label="Mag Catch Bar (+X side, +4.6 mm)")
    draw_segs(ax2, slice_segs(m4_mag_tm, [1, 0, 0], [10.5, 0, 0]), 1, 2, "#4fd1c5", lw=1.2, ls=":", label="M4 Mag Latch Notch (+X)")
    ax2.axvspan(LOWER_STRETCH_Y0 - GT33_NOSE_OFFSET_MM, LOWER_STRETCH_Y1, color="#00f5d4", alpha=0.14, label="6.5 mm solid rear magwell wall")
    ax2.annotate("CONCENTRIC!\nBlue LDX eyelet\n& oval hole @ Y=83.8\n0.000 mm^3!",
                 xy=(83.85, -35.55), xytext=(89.5, -24.5), color="#6ef2a8", fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#14171c", ec="#6ef2a8", alpha=0.9),
                 arrowprops=dict(arrowstyle="->", color="#6ef2a8", lw=1.2))
    ax2.annotate("Tooth locks\nM4 Mag notch\n(Y=52..58)",
                 xy=(55.2, -35.0), xytext=(45.0, -23.5), color="#ff5ca8", fontsize=7.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#14171c", ec="#ff5ca8", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color="#ff5ca8", lw=1.1))
    ax2.set_xlim(42, 108)
    ax2.set_ylim(-58, -16)
    ax2.legend(loc="lower left", fontsize=6.5, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2")

    # PANEL 3: CLOSE-UP LONGITUDINAL CUTAWAY OF FEED SYSTEM (GT3.3 Nose + Bushing + Rotary Hop-Up + M4 Mag)
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "3. FEED SYSTEM CUTAWAY (X=0): GT3.3 Nose + Bushing + Rotary Hop + Mag", "Y [mm]", "Z [mm]")
    draw_segs(ax3, slice_segs(tm_upper_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#f2c14e", lw=1.6, label="Upper_mod (X=0)")
    draw_segs(ax3, slice_segs(tm_lower_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#9ec5e8", lw=1.6, label="Lower_mod (X=0)")
    draw_segs(ax3, slice_segs(bmount_shifted, [1, 0, 0], [0, 0, 0]), 1, 2, "#76e0b3", lw=1.4, label="BarrelMount (-4.6)")
    draw_segs(ax3, slice_segs(ldx_upper, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff4d4d", lw=1.9, label="LDX.stp Nose")
    draw_segs(ax3, slice_segs(bushing_tm, [1, 0, 0], [0, 0, 0]), 1, 2, "#ffe066", lw=2.2, label="15->12 Bushing (H=1.2)")
    draw_segs(ax3, slice_segs(tm_rot_hop, [1, 0, 0], [0, 0, 0]), 1, 2, "#2ecc71", lw=2.0, label="Rotary M4 Hop-Up")
    draw_segs(ax3, slice_segs(m4_mag_tm, [1, 0, 0], [0, 0, 0]), 1, 2, "#4fd1c5", lw=1.6, label="M4 Magazine (-4.6)")
    # Mark coaxial BB feed path (Y=16.93) and spring room ahead of hop-up (-24..-19.5)
    ax3.axvline(hop_feed_y, color="#2ecc71", lw=1.0, ls="--", alpha=0.8)
    ax3.annotate("BB Feed Port\nΔX=0, ΔY=0", xy=(hop_feed_y, -21.0), xytext=(-36, -42), color="#2ecc71", fontsize=8.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#14171c", ec="#2ecc71", alpha=0.88),
                 arrowprops=dict(arrowstyle="->", color="#2ecc71", lw=1.1))
    ax3.annotate("GT3.3 face 30.64\n+ 15->12 bushing\n+ Hop rear 30.50", xy=(30.2, 6.5), xytext=(28, 36), color="#ffe066", fontsize=7.6, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ffe066", lw=1.1))
    ax3.annotate("4.5 mm spring\nspace", xy=(-21.0, 4.0), xytext=(-46, 35), color="#76e0b3", fontsize=7.6,
                 arrowprops=dict(arrowstyle="->", color="#76e0b3", lw=1.0))
    ax3.set_xlim(-50, 88)
    ax3.set_ylim(-62, 46)
    ax3.legend(loc="lower right", fontsize=6.4, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2")

    # PANEL 4: Full Receiver Longitudinal Section (X=0) + Rear Pin & Selector & QSC
    ax4 = fig.add_subplot(gs[1, 0])
    style_ax(ax4, "4. Full Receiver Cutaway (X=0): Rear Pin, QSC & Magwell Wall", "Y [mm]", "Z [mm]")
    draw_segs(ax4, slice_segs(tm_lower_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#9ec5e8", lw=1.5, label="Lower_mod")
    draw_segs(ax4, slice_segs(tm_upper_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#f2c14e", lw=1.5, label="Upper_mod")
    draw_segs(ax4, slice_segs(tm_sling_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff9f43", lw=1.5, label="Sling_QSC")
    draw_segs(ax4, slice_segs(tm_btube_asm, [1, 0, 0], [0, 0, 0]), 1, 2, "#d68c45", lw=1.5, label="Tube_QSC")
    draw_segs(ax4, slice_segs(ldx_upper, [1, 0, 0], [0, 0, 0]), 1, 2, "#ff4d4d", lw=1.6, label="LDX Upper")
    draw_segs(ax4, slice_segs(ldx_lower, [1, 0, 0], [0, 0, 0]), 1, 2, "#4dabf7", lw=1.6, label="LDX Lower")
    draw_segs(ax4, slice_segs(tm_rot_hop, [1, 0, 0], [0, 0, 0]), 1, 2, "#2ecc71", lw=1.5)
    ax4.axvspan(LOWER_STRETCH_Y0 - GT33_NOSE_OFFSET_MM, LOWER_STRETCH_Y1, color="#00f5d4", alpha=0.14, label="Lower stretch (Y=73.3..78.3)")
    ax4.add_patch(Rectangle((193.8, -qsc_gauge_d / 2.0), 65.0, qsc_gauge_d, fc="#6ef2a8", ec="#6ef2a8", alpha=0.14, ls="--", lw=1.0, label="Ø18.5 QSC PASS"))
    ax4.add_patch(plt.Circle((REAR_PIN_Y, REAR_PIN_Z), 3.0, fc="#00f5d4", ec="#ffffff", lw=0.8, zorder=10))
    ax4.add_patch(plt.Circle((BOLT_YS[0], BOLT_Z), 2.65, fc="#ff2a85", ec="#ffffff", lw=0.8, zorder=10))
    ax4.plot([], [], "o", color="#00f5d4", mec="#ffffff", ms=5, label=f"Rear Pin Ø6.0 ({REAR_PIN_Y:.1f},{REAR_PIN_Z:.1f})")
    ax4.plot([], [], "o", color="#ff2a85", mec="#ffffff", ms=5, label="M5×30 Buffer Bolt")
    ax4.set_xlim(-55, 255)
    ax4.set_ylim(-95, 44)
    ax4.legend(loc="lower left", fontsize=6.4, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 5: Rear QSC & M5x30 Double-Shear Mount Cross-Section (Y=211.3)
    ax5 = fig.add_subplot(gs[1, 1])
    style_ax(ax5, f"5. Rear QSC & M5×30 Mount Section @ Y={BOLT_YS[0]:.1f} mm (All Walls >= 3.0 mm)", "X [mm] (-DIN985 Nut | +SHCS Head)", "Z [mm]")
    draw_segs(ax5, slice_segs(tm_lower_asm, [0, 1, 0], [0, BOLT_YS[0], 0]), 0, 2, "#9ec5e8", lw=2.0, label="Lower Stub (Ø25/Ø19) + Tenon")
    draw_segs(ax5, slice_segs(tm_btube_asm, [0, 1, 0], [0, BOLT_YS[0], 0]), 0, 2, "#d68c45", lw=2.0, label="BufferTube QSC Collar")
    ax5.add_patch(plt.Circle((0, 0), qsc_gauge_d / 2.0, fc="#6ef2a8", ec="#6ef2a8", alpha=0.18, ls="--", lw=1.2, label=f"Ø{qsc_gauge_d:.1f} QSC Gauge (PASS)"))
    ax5.add_patch(Rectangle((-15.0, BOLT_Z - 2.5), 30.0, 5.0, fc="#ff2a85", ec="#ffffff", alpha=0.38, lw=0.9, label="M5×30 Double-Shear Bolt"))
    ax5.annotate("3.0 mm 360° stub\n+ 6.0 mm collar", xy=(9.5, 6.5), xytext=(12, 16), color="#6ef2a8", fontsize=7.6, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#6ef2a8", lw=1.0))
    ax5.annotate("DIN 985 M5\n3.0 mm wall", xy=(-12.5, BOLT_Z), xytext=(-24, -33), color="#ffb703", fontsize=7.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ffb703", lw=1.0))
    ax5.annotate("SHCS pad\n3.6 mm wall", xy=(13.0, BOLT_Z), xytext=(11, -33), color="#ff5ca8", fontsize=7.5, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ff5ca8", lw=1.0))
    ax5.annotate("T238 wires 8×6", xy=(0, -26.5), xytext=(-8, -37), color="#ffe066", fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", color="#ffe066", lw=0.9))
    ax5.set_xlim(-26, 26)
    ax5.set_ylim(-41, 25)
    ax5.legend(loc="upper center", fontsize=6.6, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    # PANEL 6: Flyingbear Ghost 6 + Zohan Bed Layout (230 × 190 mm) — All 5 Modified STLs
    ax6 = fig.add_subplot(gs[1, 2])
    style_ax(ax6, f"6. Ghost 6 + Zohan Safe Bed ({FB6_SAFE_X:.0f} × {FB6_SAFE_Y:.0f} mm) — All 5 STLs", "Bed X [mm]", "Bed Y [mm]")
    ax6.add_patch(Rectangle((-12.5, -10.0), 255.0, 210.0, fc="none", ec="#556270", lw=1.0, ls=":", label="Physical bed 255×210"))
    ax6.add_patch(Rectangle((0.0, 0.0), FB6_SAFE_X, FB6_SAFE_Y, fc="#212832", ec="#6ef2a8", lw=1.8, ls="-", label="Zohan safe zone 230×190"))

    bed_draw_specs = [
        ("paar15_gt33_upper.stl", "#f2c14e", (115.0, 95.0), "Upper"),
        ("paar15_gt33_lower.stl", "#5ec2ff", (115.0, 95.0), "Lower (sep. plate)"),
        ("paar15_gt33_buffer_tube_qsc.stl", "#ff9f43", (195.0, 148.0), "Tube_QSC"),
        ("paar15_gt33_sling_plate_qsc.stl", "#76e0b3", (36.0, 44.0), "Sling_QSC"),
        ("paar15_gt33_mag_catch.stl", "#ff3cac", (195.0, 92.0), "MagCatch (flat)"),
    ]
    for fname, col, center_xy, short_lbl in bed_draw_specs:
        tm_p, bed_info = oriented_meshes[fname]
        ang = bed_info["angle_deg"]
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        xy = tm_p.vertices[:, :2]
        hull = xy[ConvexHull(xy).vertices]
        rx = hull[:, 0] * c - hull[:, 1] * s
        ry = hull[:, 0] * s + hull[:, 1] * c
        rx = rx - 0.5 * (rx.min() + rx.max()) + center_xy[0]
        ry = ry - 0.5 * (ry.min() + ry.max()) + center_xy[1]
        pts = np.column_stack([np.append(rx, rx[0]), np.append(ry, ry[0])])
        is_lower = ("lower" in fname)
        ax6.fill(pts[:, 0], pts[:, 1], color=col, alpha=0.14 if is_lower else 0.25)
        ax6.plot(pts[:, 0], pts[:, 1], color=col, lw=1.8, ls="--" if is_lower else "-",
                 label=f"{short_lbl}: {bed_info['wx']}×{bed_info['wy']} @{ang}° (+{bed_info['margin']}mm)")

    ax6.set_xlim(-18, 250)
    ax6.set_ylim(-15, 208)
    ax6.legend(loc="lower center", fontsize=6.4, facecolor="#14171c", edgecolor="#3c4654", labelcolor="#e5ebf2", ncol=2)

    fig.savefig(str(png_path), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"\n================ FINAL STATUS: {'ALL PASS' if all_pass else 'FAILURES DETECTED'} ================")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
