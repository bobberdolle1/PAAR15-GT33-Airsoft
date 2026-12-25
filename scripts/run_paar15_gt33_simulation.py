#!/usr/bin/env python3
"""PAAR15 × GT3.3 Rev 2.1: numerical scenarios, reference CAD audit and replay.

Exit 1: a required input/check failed. Exit 2: incomplete CAD audit.
Exit 0: calculations completed, NOT a certification of the physical prototype.
"""

from __future__ import annotations

import argparse
from functools import cache
import hashlib
import math
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import trimesh
import manifold3d

from simulation_views import publish

SCRIPT_DIR = Path(__file__).resolve().parent
GLB_NAME = "paar15_gt33_assembly_preview.glb"
BODY_FILES = tuple(
    f"paar15_gt33_{part}.stl" for part in ("lower", "upper", "mag_catch", "buffer_tube_qsc", "sling_plate_qsc")
)


def resolve_paths(
    glb_override: str | None = None, stl_dir_override: str | None = None, out_dir_override: str | None = None
) -> dict[str, Path | None]:
    root = SCRIPT_DIR.parent
    public = SCRIPT_DIR.name == "scripts"
    default_stl = root / "stl" / "body" if public else root / "cad" / "paar15_gt33_output"
    stl = Path(stl_dir_override).resolve() if stl_dir_override else default_stl
    out = Path(out_dir_override).resolve() if out_dir_override else (root / "media" if public else SCRIPT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    # Never silently replace an explicit path with a different assembly.
    if glb_override:
        glb = Path(glb_override).resolve()
    else:
        folders = (
            [stl]
            if stl_dir_override
            else [
                stl,
                root / "cad" / "paar15_gt33_output",
                root / "cad",
                root / "media",
                SCRIPT_DIR,
            ]
        )
        glb = next((p / GLB_NAME for p in folders if (p / GLB_NAME).is_file()), None)
    return {"out_dir": out, "glb_path": glb, "stl_dir": stl}


# ==============================================================================
# MODULE 1: 1D COMPRESSIBLE INTERNAL BALLISTICS & SHOT TIMING
# ==============================================================================
P0 = 101325.0  # Ambient pressure, Pa
T0 = 293.15  # Ambient temperature, K
R_AIR = 287.05  # Specific gas constant, J/(kg*K)
GAMMA = 1.40  # Diatomic heat capacity ratio
RHO0 = P0 / (R_AIR * T0)  # Ambient air density, kg/m^3

D_CYL = 23.80e-3  # Standard AEG cylinder ID, m
A_CYL = math.pi / 4.0 * D_CYL**2  # 444.88 mm^2
D_BAR = 6.03e-3  # Inner barrel ID, m
A_BAR = math.pi / 4.0 * D_BAR**2  # 28.56 mm^2
D_BB = 5.95e-3  # Precision BB diameter, m
A_ANN = math.pi / 4.0 * (D_BAR**2 - D_BB**2)  # 0.752 mm^2 annular gap around BB
D_NOZ = 4.40e-3  # Cylinder-head stem / nozzle bore, m
A_NOZ = math.pi / 4.0 * D_NOZ**2  # 15.21 mm^2

V_DEAD = 0.80e-6  # Dead volume (head cone + nozzle + hop chamber), m^3
STROKE = 0.054  # Effective 16T piston stroke with 2 mm AoE pad, m
M_PISTON = 0.025  # Piston + POM head + 1/3 spring moving mass, kg
PRELOAD = 0.035  # Installed spring preload on bearing guide, m
F_FRIC_P = 4.0  # O-ring + rail Coulomb friction, N
C_VISC_P = 2.0  # O-ring hydrodynamic & port viscous damping, N*s/m
F_HOP_STATIC = 2.2  # Bucking lip static retention force, N
F_HOP_DYN = 0.45  # Hop patch dynamic friction (first 10 mm), N
K_NOZ_LOSS = 1.65  # Minor loss coeff across head cone + 4.4 mm stem + nozzle
CD_ANN = 0.12  # Annular blowby discharge coefficient past spherical BB
N_POLY = 1.25  # Polytropic exponent (fast compression + barrel heat transfer)

L_COMP_STOCK = 0.020  # Estimate from PDW photos, not a measured stroke
L_COMP_TYPE0 = 0.054  # Full unported 100% Type 0 cylinder (with 2 mm AoE)


def choked_mass_flux(p: float, rho: float) -> float:
    """Isentropic orifice mass flux [kg/(s*m^2)] discharging to ambient P0."""
    if p <= P0:
        return 0.0
    pr = P0 / p
    crit = (2.0 / (GAMMA + 1.0)) ** (GAMMA / (GAMMA - 1.0))
    if pr <= crit:
        return math.sqrt(GAMMA * p * rho) * (2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0)))
    return math.sqrt(2.0 * p * rho * GAMMA / (GAMMA - 1.0) * (pr ** (2.0 / GAMMA) - pr ** ((GAMMA + 1.0) / GAMMA)))


def simulate_shot_1d(
    k_spring: float,
    l_comp: float,
    l_bar: float,
    bb_mass: float,
    dt: float = 1e-6,
    record: bool = False,
    *,
    impact_mass: float | None = None,
    dry: bool = False,
) -> dict[str, Any]:
    """Semi-implicit Euler, SI. The integration mass includes part of the spring.
    Stop at exit, or continue to contact for the impact-only branch. No invented contact times.
    """
    x = v = y = u = 0.0
    m_air = None
    t_seal = t_start = t_impact = None
    peak = P0
    trace = []
    travel = l_bar - 0.005  # assumed initial seating
    for step in range(math.ceil(0.035 / dt)):
        t = step * dt
        if m_air is None and x >= STROKE - l_comp:
            t_seal = t
            m_air = RHO0 * (A_CYL * l_comp + V_DEAD)

        p_cyl = p_bb = P0
        if m_air is not None:
            vol = A_CYL * (STROKE - x) + V_DEAD + A_BAR * y
            rho = m_air / vol
            p_cyl = P0 * (rho / RHO0) ** N_POLY
            peak = max(peak, p_cyl)
            if dry or y >= travel:
                vent = 0.90 * A_NOZ if dry else 0.85 * A_BAR
                m_air -= vent * choked_mass_flux(p_cyl, rho) * dt
            else:
                v_noz = (A_BAR / A_NOZ) * u
                p_bb = max(p_cyl - K_NOZ_LOSS * 0.5 * rho * v_noz**2, 0.25 * P0)
                if t_start is not None and p_bb > P0:
                    m_air -= CD_ANN * A_ANN * choked_mass_flux(p_bb, rho) * dt
            if m_air <= 0:
                raise ArithmeticError("Non-positive air mass")

        if record and (step % 20 == 0 or y >= travel):
            trace.append(
                [round(t * 1e3, 3), round(x * 1e3, 3), round(p_cyl / 1e5, 3), round(y * 1e3, 3), round(u, 2)]
            )
        if y >= travel and impact_mass is None:
            return {
                "energy_J": 0.5 * bb_mass * u * u,
                "velocity_ms": u,
                "cvr": round(A_CYL * l_comp / (A_BAR * l_bar), 2),
                "t_seal_ms": round(t_seal * 1e3, 3),
                "t_bb_start_ms": round(t_start * 1e3, 3),
                "t_impact_ms": None if t_impact is None else round(t_impact * 1e3, 3),
                "t_exit_ms": round(t * 1e3, 3),
                "p_max_bar": round(peak / 1e5, 3),
                "piston_pct_at_exit": round(x / STROKE * 100, 1),
                "trace": trace,
            }

        if t_impact is None:
            f_spring = k_spring * (PRELOAD + STROKE - x)
            f_gas = (p_cyl - P0) * A_CYL
            f_net = f_spring - f_gas - math.copysign(F_FRIC_P, v) - C_VISC_P * v
            v += (f_net / M_PISTON) * dt
            x += v * dt
            if x >= STROKE:
                t_impact = t + dt
                if impact_mass is not None:
                    return {
                        "v_impact_ms": round(v, 3),
                        "ke_impact_J": round(0.5 * impact_mass * v * v, 3),
                        "p_max_bar": round(peak / 1e5, 3),
                        "p_at_impact_bar": round(p_cyl / 1e5, 3),
                        "f_gas_impact_N": round(max(f_gas, 0), 2),
                        "f_spring_impact_N": round(f_spring, 2),
                        "t_impact_ms": round(t_impact * 1e3, 3),
                    }
                x, v = STROKE, 0.0
        if not dry and y < travel:
            fp = (p_bb - P0) * A_BAR
            if t_start is None and fp > F_HOP_STATIC:
                t_start = t
            if t_start is not None:
                fr = (F_HOP_DYN if y < 0.010 else 0.025) + 0.5 * RHO0 * 1.10 * A_BAR * u * u
                u = max(0.0, u + ((fp - fr) / bb_mass) * dt)
                y = min(travel, y + u * dt)
    raise ArithmeticError("No requested exit or impact within 35 ms")


@cache
def calibrate_spring(
    target_j: float, l_comp: float = L_COMP_TYPE0, l_bar: float = 0.363, bb_mass: float = 0.20e-3
) -> float:
    lo, hi = 200.0, 5000.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if simulate_shot_1d(mid, l_comp, l_bar, bb_mass)["energy_J"] < target_j:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_ballistics_suite() -> dict[str, Any]:
    print("=== [1/4] Running 1D Compressible Internal Ballistics & Timing Suite ===")
    # Calibrate M-ratings on exact standard reference (363 mm + Type 0 @ 0.20 g):
    k110 = calibrate_spring(1.21)  # M110 = 110 m/s @ 0.20 g
    k118 = calibrate_spring(1.39)  # Stock ~M115-120 (~118 m/s @ 0.20 g)
    k130 = calibrate_spring(1.69)  # SHS M130 = 130 m/s @ 0.20 g
    k140 = calibrate_spring(1.96)  # M140 = 140 m/s @ 0.20 g

    springs_meta = {
        "M110_ref": {"k_Nm": round(k110, 1), "F_cocked_N": round(k110 * (PRELOAD + STROKE), 1)},
        "Stock_M115_120": {"k_Nm": round(k118, 1), "F_cocked_N": round(k118 * (PRELOAD + STROKE), 1)},
        "SHS_M130": {"k_Nm": round(k130, 1), "F_cocked_N": round(k130 * (PRELOAD + STROKE), 1)},
        "M140": {"k_Nm": round(k140, 1), "F_cocked_N": round(k140 * (PRELOAD + STROKE), 1)},
    }

    # Separate historical configurations. Ranges are observations, not a statistical sample.
    pdw = []
    for stage, spring, k, grams, readings in [
        ("Stock", "Stock", k118, 0.25, [105.4, 103.9]),
        ("03–04.12", "M110", k110, 0.25, [103.3, 102.6]),
        ("04.12", "M130", k130, 0.25, [104.8, 105.7]),
        ("04.12", "M130", k130, 0.20, [118.5, 121.0]),
        ("21–22.12", "M110", k110, 0.20, [99.9]),
        ("21–22.12", "M110", k110, 0.25, [85.3, 86.3, 88.0]),
        ("21.12", "M130", k130, 0.20, [116.9]),
        ("21.12", "M130", k130, 0.25, [99.9]),
        ("21.12", "M130", k130, 0.32, [90.9]),
        ("24.12", "M110", k110, 0.25, [97.6, 97.6, 98.2]),
    ]:
        model = simulate_shot_1d(k, L_COMP_STOCK, 0.200, grams * 1e-3)
        pdw.append(
            {
                "stage": stage,
                "spring": spring,
                "bb_g": grams,
                "measured_ms": readings,
                "model_ms": round(model["velocity_ms"], 2),
                "model_J": round(model["energy_J"], 4),
                "differences_pct": [round((model["velocity_ms"] / v - 1) * 100, 1) for v in readings],
            }
        )

    # Main scenario matrix
    scenarios = [
        ("Forest_M4_363mm", 0.363, [("Stock_M115_120", k118), ("SHS_M130", k130)], [0.20, 0.25, 0.28, 0.32]),
        ("DMR_430mm", 0.430, [("SHS_M130", k130), ("M140", k140)], [0.20, 0.32, 0.36, 0.40]),
        ("DMR_455mm", 0.455, [("SHS_M130", k130), ("M140", k140)], [0.20, 0.32, 0.36, 0.40]),
    ]
    matrix: dict[str, Any] = {}
    replay = []
    for sc_name, l_bar, sp_list, bbs in scenarios:
        matrix[sc_name] = {}
        print(f"\n  --- {sc_name} (L={l_bar*1e3:.0f} mm, V_bar={A_BAR*l_bar*1e6:.2f} cm^3) ---")
        for s_name, k in sp_list:
            matrix[sc_name][s_name] = {}
            for c_name, lc in [("Stock_20mm", L_COMP_STOCK), ("Type0_54mm", L_COMP_TYPE0)]:
                rows = {}
                summary_parts = []
                for bb_g in bbs:
                    r = simulate_shot_1d(k, lc, l_bar, bb_g * 1e-3, record=True)
                    if bb_g == 0.20:
                        e20 = r["energy_J"]
                    r["joule_creep_pct"] = round((r["energy_J"] / e20 - 1.0) * 100.0, 1)
                    limit = 1.70 if sc_name == "Forest_M4_363mm" else 2.20
                    r["scenario_ceiling_J"] = limit
                    r["above_scenario_ceiling"] = r["energy_J"] > limit
                    r["energy_J"] = round(r["energy_J"], 5)
                    r["velocity_ms"] = round(r["velocity_ms"], 2)
                    replay.append(
                        {
                            "scenario": sc_name,
                            "spring": s_name,
                            "cylinder": c_name,
                            "bb_g": bb_g,
                            "travel_mm": round(l_bar * 1000 - 5),
                            "points": r.pop("trace"),
                        }
                    )
                    rows[f"{bb_g:.2f}g"] = r
                    summary_parts.append(
                        f"{bb_g:.2f}g:{r['energy_J']:.2f}J({r['velocity_ms']:.1f}m/s,{r['joule_creep_pct']:+.1f}%)"
                    )
                matrix[sc_name][s_name][c_name] = rows
                print(
                    f"    {s_name:14s} | {c_name:10s} (CVR={rows['0.20g']['cvr']:4.2f}) | "
                    + " | ".join(summary_parts)
                )

    # Same time samples as the player, with stable shot IDs for Blender and the film.
    trailer_traces = {}
    for run in replay:
        if run["cylinder"] != "Type0_54mm" and run["scenario"] != "DMR_430mm":
            continue
        if (run["scenario"], run["spring"], run["bb_g"]) == ("Forest_M4_363mm", "Stock_M115_120", 0.28):
            trailer_traces["M4_363_M118_028_Type0"] = run["points"]
        if (run["scenario"], run["spring"], run["bb_g"]) == ("DMR_430mm", "M140", 0.36):
            trailer_traces["DMR_430_M140_036_" + run["cylinder"].split("_")[0]] = run["points"]

    timing = timing_scenarios(springs_meta)
    # Step-halving isolates integration sensitivity, not physical accuracy.
    sensitivity = []
    for spring, k, length, mass in [("Stock_M115_120", k118, 0.363, 0.28), ("M140", k140, 0.430, 0.36)]:
        for lc in (L_COMP_STOCK, L_COMP_TYPE0):
            a, b = [simulate_shot_1d(k, lc, length, mass * 1e-3, dt=step) for step in (1e-6, 0.5e-6)]
            sensitivity.append(
                {
                    "spring": spring,
                    "barrel_mm": round(length * 1000),
                    "bb_g": mass,
                    "compression_mm": round(lc * 1000),
                    "v_1us_ms": round(a["velocity_ms"], 6),
                    "v_half_us_ms": round(b["velocity_ms"], 6),
                    "delta_v_ms": round(b["velocity_ms"] - a["velocity_ms"], 6),
                }
            )
    return {
        "springs": springs_meta,
        "pdw_comparison": pdw,
        "matrix": matrix,
        "timing": timing,
        "integrator": "semi-implicit Euler",
        "step_us": 1.0,
        "step_sensitivity": sensitivity,
        "piston_effective_g": M_PISTON * 1e3,
        "stroke_mm": STROKE * 1e3,
        "replay_columns": ["time_ms", "piston_mm", "absolute_pressure_bar", "bb_mm", "velocity_ms"],
        "replay": replay,
        "animation_traces": trailer_traces,
    }


def timing_scenarios(springs: dict) -> dict:
    """Compare the two incompatible historical assumptions; neither is a GT3.3 measurement."""
    no_load = 19500.0 / (60.0 * 18.0)
    slope = (no_load - 16.4) / springs["Stock_M115_120"]["F_cocked_N"]
    result = {}
    for name in ("Stock_M115_120", "SHS_M130", "M140"):
        rps = no_load - slope * springs[name]["F_cocked_N"]
        window = 1000 / rps * 25 / 360
        cases = []
        for source, stroke, mass, force in [("script", 9.5, 3.5, 9.5), ("archive", 14.0, 7.0, 7.0)]:
            # mm × g = 10^-6 m kg, giving milliseconds after sqrt.
            time_ms = math.sqrt(2 * stroke * mass / force)
            cases.append(
                {
                    "source": source,
                    "stroke_mm": stroke,
                    "moving_mass_g": mass,
                    "force_N": force,
                    "return_ms": round(time_ms, 3),
                    "margin_ms": round(window - time_ms, 3),
                    "closed_in_model": time_ms < window,
                }
            )
        result[name] = {
            "est_rps_11v": round(rps, 1),
            "cam_lead_deg": 25,
            "window_ms": round(window, 3),
            "cases": cases,
            "status": "UNVERIFIED",
        }
    return result


# ==============================================================================
# MODULE 2: 3D KINEMATIC & COLLISION SIMULATION (MANIFOLD3D + TRIMESH)
# ==============================================================================
def tm_to_man_clean(m: trimesh.Trimesh) -> manifold3d.Manifold:
    """Convert trimesh (even GLB-split vertex normals) to exact watertight manifold3d.Manifold."""
    mm = m.copy()
    mm.merge_vertices()
    mesh = manifold3d.Mesh(
        vert_properties=np.asarray(mm.vertices, dtype=np.float32),
        tri_verts=np.asarray(mm.faces, dtype=np.uint32),
    )
    mesh.merge()
    return manifold3d.Manifold(mesh)


def cyl_y_man(
    radius: float, y0: float, y1: float, cx: float = 0.0, cz: float = 0.0, segs: int = 64
) -> manifold3d.Manifold:
    return (
        manifold3d.Manifold.cylinder(y1 - y0, radius, radius, segs, False)
        .rotate([-90.0, 0.0, 0.0])
        .translate([cx, y0, cz])
    )


def cyl_x_man(
    radius: float, x0: float, x1: float, cy: float = 0.0, cz: float = 0.0, segs: int = 48
) -> manifold3d.Manifold:
    return (
        manifold3d.Manifold.cylinder(x1 - x0, radius, radius, segs, False)
        .rotate([0.0, 90.0, 0.0])
        .translate([x0, cy, cz])
    )


VOLUME_TOL = 1e-4  # mm³. Small residuals are within tolerance, not proof of clearance.
MESH_ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, struct.error)


def inter_vol(a: manifold3d.Manifold, b: manifold3d.Manifold) -> float:
    intersection = a ^ b
    v = float(intersection.volume())
    if intersection.status() != manifold3d.Error.NoError or not math.isfinite(v) or v < -VOLUME_TOL:
        raise ValueError(f"Invalid intersection: {intersection.status()}, volume={v}")
    return 0.0 if v <= VOLUME_TOL else v


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_stls(stl_dir: Path) -> list[dict]:
    rows = []
    for fname in BODY_FILES:
        row = {"file": fname, "pass": False}
        rows.append(row)
        path = stl_dir / fname
        if not path.is_file():
            row["error"] = "Missing STL"
            continue
        try:
            row["sha256"] = _digest(path)
            m = trimesh.load(str(path), force="mesh")
            if m.is_empty or not np.isfinite(m.vertices).all():
                raise ValueError("Empty or non-finite mesh")
            row.update(
                extents_mm=np.round(m.extents, 2).tolist(),
                volume_cm3=round(float(m.volume) / 1000, 3),
                watertight=bool(m.is_watertight),
                winding=bool(m.is_winding_consistent),
                degen_faces=int((m.area_faces <= 1e-10).sum()),
                zmin_mm=round(float(m.bounds[0, 2]), 5),
            )
            row["pass"] = bool(m.is_volume and row["degen_faces"] == 0 and abs(m.bounds[0, 2]) < 1e-3)
            if not row["pass"]:
                row["error"] = "Invalid volume, winding, triangles or Z origin"
        except MESH_ERRORS as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
    return rows


def run_3d_kinematic_suite(glb_path: Path | None, stl_dir: Path) -> dict[str, Any]:
    print("\n=== [2/4] Reference CAD and print mesh audit ===")
    rows = audit_stls(stl_dir)
    result = {
        "available": False,
        "all_pass": False,
        "stl_audit": rows,
        "tolerance_mm3": VOLUME_TOL,
        "mesh_status": "PASS" if all(r["pass"] for r in rows) else "FAIL",
        "cad_status": "SKIP",
        "assembly_match": "UNVERIFIED",
    }
    if glb_path is None:
        result["reason"] = "No assembly GLB found; CAD checks skipped"
        return result
    if not glb_path.is_file():
        result.update(cad_status="FAIL", reason="Explicit GLB not found")
        return result
    try:
        result["glb_sha256"] = _digest(glb_path)
        scene = trimesh.load(str(glb_path), force="scene")
        hashes = scene.metadata.get("stl_sha256")
        if hashes is not None:
            match = hashes == {r["file"]: r.get("sha256") for r in rows}
            result["assembly_match"] = "PASS" if match else "FAIL"
        # GLB node transforms matter even if a future exporter no longer bakes them.
        mans = {}
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            if key in mans:
                raise ValueError(f"Ambiguous duplicate instances of {key}")
            geom = scene.geometry[key]
            if not np.array_equal(transform, np.eye(4)):
                geom = geom.copy().apply_transform(transform)
            body = tm_to_man_clean(geom)
            if body.status() != manifold3d.Error.NoError or body.is_empty() or not body.volume() > 0:
                raise ValueError(f"{key}: invalid solid ({body.status()})")
            mans[key] = body
        checks = _sweep(mans)
        result.update(checks, available=True, cad_status="PASS" if checks["all_pass"] else "FAIL")
        result["all_pass"] = all(result[k] == "PASS" for k in ("cad_status", "mesh_status", "assembly_match"))
        result["section"] = measure_ldx_critical_section(mans["ldx_gt33_upper_7075"])
        if result["all_pass"] and "mount" in scene.metadata:
            result["mount"] = measure_mount(mans, scene.metadata["mount"])
    except MESH_ERRORS as exc:
        result.update(cad_status="FAIL", all_pass=False, reason=f"{type(exc).__name__}: {exc}")
    return result


def _sweep(mans: dict[str, manifold3d.Manifold]) -> dict[str, Any]:
    result = {}
    all_pass = True
    # 1) Finite samples; the overlap with the reference magazine is not a lock test.
    print("  [2A] Mag-Release Stroke Sweep (0.00 -> 4.00 mm, step 0.25 mm):")
    mag_stroke_frames = []
    unlock_stroke = None
    dropfree_stroke = None
    mag_m1 = mans["m4_magazine_shifted_ref"].translate([0.0, 0.0, -1.0])
    mag_m5 = mans["m4_magazine_shifted_ref"].translate([0.0, 0.0, -5.0])
    for idx in range(17):
        s = round(idx * 0.25, 2)
        mc_s = mans["paar15_gt33_mag_catch"].translate([s, 0.0, 0.0])
        mb1_s = mans["mag_button1_right"].translate([s, 0.0, 0.0])
        v_rest = inter_vol(mc_s, mans["m4_magazine_shifted_ref"])
        v_stop = inter_vol(mc_s, mag_m1)
        v_wall = inter_vol(mc_s, mag_m5)
        v_mc_low = inter_vol(mc_s, mans["paar15_gt33_lower"])
        v_mc_ldx = inter_vol(mc_s, mans["ldx_gt33_lower_7075"])
        v_mb1_low = inter_vol(mb1_s, mans["paar15_gt33_lower"])
        v_mb1_ldx = inter_vol(mb1_s, mans["ldx_gt33_lower_7075"])
        if unlock_stroke is None and not (v_rest or v_stop):
            unlock_stroke = s
        if dropfree_stroke is None and not (v_rest or v_stop or v_wall):
            dropfree_stroke = s
        ok = not any((v_rest, v_mc_low, v_mc_ldx, v_mb1_low, v_mb1_ldx))
        if idx == 0:
            # A seated tooth must clear the recess but block attempted removal.
            ok &= v_stop > 0 and v_wall > 0
        all_pass &= ok
        mag_stroke_frames.append(
            {
                "stroke_mm": s,
                "mag_seated_mm3": v_rest,
                "mag_stop_1mm_mm3": v_stop,
                "mag_upper_wall_vol_mm3": v_wall,
                "mc_vs_lower_mm3": v_mc_low,
                "mc_vs_ldx_eyelet_mm3": v_mc_ldx,
                "btn1_vs_lower_mm3": v_mb1_low,
                "btn1_vs_ldx_mm3": v_mb1_ldx,
                "pass": ok,
            }
        )
        if idx <= 10 or s in (3.0, 3.5, 4.0):
            print(
                f"    s={s:4.2f} mm | seated={v_rest:6.2f} | stop(-1)={v_stop:6.2f}"
                f" | wall(-5)={v_wall:6.2f} | MC vs Low={v_mc_low:.4f} | MC vs LDX={v_mc_ldx:.4f}"
                f" | Btn1 vs LDX={v_mb1_ldx:.4f} [{'PASS' if ok else 'FAIL'}]"
            )

    # 2) M4 Magazine Insertion / Drop-Free Trajectory: Z = -60 -> 0 mm (step 5 mm)
    if dropfree_stroke is None or dropfree_stroke > 2.5 or not unlock_stroke:
        all_pass = False
    print(f"  [2B] Magazine sweep: first sampled clear position = {dropfree_stroke} mm")
    mag_traj_frames = []
    if dropfree_stroke is not None:
        mc_pressed = mans["paar15_gt33_mag_catch"].translate([dropfree_stroke, 0.0, 0.0])
    for dz in range(-60, 5, 5) if dropfree_stroke is not None else ():
        mag_z = mans["m4_magazine_shifted_ref"].translate([0.0, 0.0, float(dz)])
        v_low = inter_vol(mag_z, mans["paar15_gt33_lower"])
        v_ldx_l = inter_vol(mag_z, mans["ldx_gt33_lower_7075"])
        v_ldx_u = inter_vol(mag_z, mans["ldx_gt33_upper_7075"])
        v_hop = inter_vol(mag_z, mans["rotary_m4_hopup_ref"])
        v_mc_rest = inter_vol(mag_z, mans["paar15_gt33_mag_catch"])
        v_mc_free = inter_vol(mag_z, mc_pressed)
        ok = not any((v_low, v_ldx_l, v_ldx_u, v_mc_free, v_hop))
        all_pass &= ok
        mag_traj_frames.append(
            {
                "dz_mm": dz,
                "vs_lower_mm3": v_low,
                "vs_ldx_lower_mm3": v_ldx_l,
                "vs_ldx_upper_mm3": v_ldx_u,
                "vs_hopup_mm3": v_hop,
                "vs_mc_rest_mm3": v_mc_rest,
                "vs_mc_pressed_mm3": v_mc_free,
                "drop_free_pass": ok,
            }
        )
        print(
            f"    dZ={dz:3d} mm | vs Lower={v_low:.4f} | vs LDX={v_ldx_l+v_ldx_u:.4f} | vs Hop={v_hop:5.2f} | MC(rest)={v_mc_rest:5.2f} | MC(free)={v_mc_free:.4f} [{'PASS' if ok else 'FAIL'}]"
        )

    # 3) Gauge outside the rear face only. Does not test unlocking or rotation.
    print("  [2C] QSC gauge outside LDX, Y = 193.8 -> 360 mm")
    bolt_m5 = cyl_x_man(2.50, -28.5, 21.5, 211.30, -17.50, segs=48)
    qsc_frames = []
    # Guide starts exiting GT3.3 upper rear face (Y=193.66) through Lower stub + Sling + BufferTube to Y=360
    for y_start in np.linspace(193.8, 315.0, 12).round(3).tolist():
        y_end = round(y_start + 45, 3)
        guide_seg = cyl_y_man(9.25, float(y_start), float(y_end), 0.0, 0.0, segs=64)
        v_low = inter_vol(guide_seg, mans["paar15_gt33_lower"])
        v_slg = inter_vol(guide_seg, mans["paar15_gt33_sling_plate_qsc"])
        v_btb = inter_vol(guide_seg, mans["paar15_gt33_buffer_tube_qsc"])
        v_blt = inter_vol(guide_seg, bolt_m5)
        v_ldx = inter_vol(guide_seg, mans["ldx_gt33_upper_7075"])
        ok = v_low == 0.0 and v_slg == 0.0 and v_btb == 0.0 and v_blt == 0.0 and v_ldx == 0.0
        all_pass &= ok
        qsc_frames.append(
            {
                "y_start_mm": y_start,
                "y_end_mm": y_end,
                "vs_ldx_upper_mm3": v_ldx,
                "vs_lower_mm3": v_low,
                "vs_sling_mm3": v_slg,
                "vs_tube_mm3": v_btb,
                "vs_m5_bolt_mm3": v_blt,
                "pass": ok,
            }
        )
    # Also continuous full tunnel gauge Y = 193.8 -> 360.0 mm
    qsc_full = cyl_y_man(9.25, 193.80, 360.0, 0.0, 0.0, segs=64)
    qsc_full_vols = {
        "Lower": inter_vol(qsc_full, mans["paar15_gt33_lower"]),
        "SlingPlate": inter_vol(qsc_full, mans["paar15_gt33_sling_plate_qsc"]),
        "BufferTube": inter_vol(qsc_full, mans["paar15_gt33_buffer_tube_qsc"]),
        "M5x50_Bolt": inter_vol(qsc_full, bolt_m5),
        "LDX_Upper": inter_vol(qsc_full, mans["ldx_gt33_upper_7075"]),
    }
    qsc_full_ok = all(v == 0.0 for v in qsc_full_vols.values())
    all_pass &= qsc_full_ok
    print(f"    Full QSC tunnel Y=[193.8..360.0] Ø18.50 mm: {qsc_full_vols} [{'PASS' if qsc_full_ok else 'FAIL'}]")

    # 4) Specified non-contact pairs only, not a full pairwise matrix.
    print("  [2D] Selected non-contact pairs:")
    pairs = [
        ("paar15_gt33_lower", "paar15_gt33_upper"),
        ("paar15_gt33_mag_catch", "m4_magazine_shifted_ref"),
        ("paar15_gt33_lower", "ldx_gt33_lower_7075"),
        ("paar15_gt33_lower", "ldx_gt33_upper_7075"),
        ("paar15_gt33_upper", "ldx_gt33_upper_7075"),
        ("paar15_gt33_upper", "ldx_gt33_lower_7075"),
        ("paar15_gt33_lower", "paar15_gt33_sling_plate_qsc"),
        ("paar15_gt33_lower", "paar15_gt33_buffer_tube_qsc"),
        ("paar15_gt33_sling_plate_qsc", "paar15_gt33_buffer_tube_qsc"),
        ("paar15_gt33_buffer_tube_qsc", "simplified_stock_bit"),
        ("paar15_gt33_upper", "rotary_m4_hopup_ref"),
        ("paar15_gt33_lower", "rotary_m4_hopup_ref"),
        ("barrel_mount_shifted", "rotary_m4_hopup_ref"),
        ("ldx_gt33_upper_7075", "rotary_m4_hopup_ref"),
        ("gt33_nose_bushing_15to12", "ldx_gt33_upper_7075"),
        ("gt33_nose_bushing_15to12", "rotary_m4_hopup_ref"),
        ("m4_magazine_shifted_ref", "paar15_gt33_lower"),
        ("m4_magazine_shifted_ref", "ldx_gt33_lower_7075"),
        ("m4_magazine_shifted_ref", "ldx_gt33_upper_7075"),
        ("paar15_gt33_mag_catch", "paar15_gt33_lower"),
        ("paar15_gt33_mag_catch", "ldx_gt33_lower_7075"),
        ("mag_button1_right", "paar15_gt33_lower"),
        ("mag_button1_right", "ldx_gt33_lower_7075"),
        ("mag_button_2_left_ambi", "paar15_gt33_lower"),
        ("rear_pin_aligned", "paar15_gt33_lower"),
        ("rear_pin_aligned", "ldx_gt33_lower_7075"),
        ("rear_pin_aligned", "ldx_gt33_upper_7075"),
        ("front_pin_shifted", "paar15_gt33_lower"),
        ("front_pin_shifted", "paar15_gt33_upper"),
    ]
    collision_matrix = []
    for a_name, b_name in pairs:
        v = inter_vol(mans[a_name], mans[b_name])
        ok = v == 0.0
        all_pass &= ok
        collision_matrix.append({"part_a": a_name, "part_b": b_name, "volume_mm3": v, "pass": ok})
    n_zero = sum(1 for r in collision_matrix if r["pass"])
    print(f"    {n_zero}/{len(collision_matrix)} within {VOLUME_TOL:g} mm³")
    result.update(
        {
            "all_pass": all_pass,
            "mag_release_unlock_stroke_mm": unlock_stroke,
            "mag_release_dropfree_stroke_mm": dropfree_stroke,
            "mag_release_last_sample_mm": mag_stroke_frames[-1]["stroke_mm"],
            "mag_seated_clearance_mm": round(mans["paar15_gt33_mag_catch"].min_gap(mans["m4_magazine_shifted_ref"], 5), 4),
            "mag_stroke_frames": mag_stroke_frames,
            "mag_trajectory_frames": mag_traj_frames,
            "qsc_sweep_frames": qsc_frames,
            "qsc_full_tunnel_mm3": qsc_full_vols,
            "collision_matrix": collision_matrix,
            "collision_zero_count": f"{n_zero}/{len(collision_matrix)}",
        }
    )
    return result


# ==============================================================================
# MODULE 3: CLASSICAL ANALYTICAL STRENGTH OF MATERIALS (NOT FEA!)
# ==============================================================================
def _section_modulus(section: manifold3d.CrossSection) -> tuple[float, float]:
    """Net centroidal Ix and minimum Wx in XZ. Inner loops are oppositely wound."""
    area = section.area()
    if not area > 0:
        raise ValueError("Empty stock section")
    first = second = 0.0
    for polygon in section.to_polygons():
        x, z = polygon.T
        xn, zn = np.roll(polygon, -1, axis=0).T
        cross = x * zn - xn * z
        first += cross @ (z + zn) / 6
        second += cross @ (z * z + z * zn + zn * zn) / 12
    zc = first / area
    ix = second - first * zc
    _, lo, _, hi = section.bounds()
    if not (ix > 0 and lo < zc < hi):
        raise ValueError("Invalid stock section")
    return float(ix), float(ix / max(hi - zc, zc - lo))


def measure_mount(mans: dict, mount: dict) -> dict:
    """Net sections of the actual GLB. Assume full moment in each member through the lap."""
    stub = mans["paar15_gt33_lower"].rotate([-90, 0, 0])
    tube = mans["paar15_gt33_buffer_tube_qsc"].rotate([-90, 0, 0])
    root = mans["paar15_gt33_sling_plate_qsc"].bounding_box()[1]
    end = mans["simplified_stock_bit"].bounding_box()[4]
    tube_start, tube_end = -tube.bounding_box()[5], -tube.bounding_box()[2]
    by, bz, radius = mount["bolt_y"], mount["bolt_z"], mount["bore_mm"] / 2
    lap_end, shoulder = mount["tenon_end_y"], mount["collar_end_y"]
    if not (root < tube_start < by - radius < by + radius < lap_end < shoulder < tube_end < end):
        raise ValueError("Inconsistent stock mount")
    # Sample both bearing faces just outside the through bore, not the gross envelope.
    def bearing_width(part, x0, x1):
        strip = manifold3d.CrossSection.square([x1 - x0, 0.1]).translate([x0, bz - 0.05])
        return min((part.slice(-y) ^ strip).area() / 0.1 for y in (by - radius - 0.05, by + radius + 0.05))

    cheeks = [bearing_width(tube, -40, 0), bearing_width(tube, 0, 40)]
    tenon = bearing_width(stub, -40, 40)
    if min(*cheeks, tenon) <= 0:
        raise ValueError("Missing bolt bearing face")

    def critical(part, start, stop, extra=()):
        # Include the exact bolt plane and both sides of shoulders between grid points.
        planes = [*np.arange(start + 0.01, stop, 0.25), stop - 0.01, *extra]
        worst = None
        for y in planes:
            ix, wx = _section_modulus(part.slice(-float(y)))
            ratio = (end - y) / wx
            if worst is None or ratio > worst["MPa_per_N"]:
                worst = {"y_mm": round(float(y), 3), "Ix_mm4": round(ix, 1),
                         "Wx_mm3": round(wx, 1), "MPa_per_N": float(ratio)}
        return worst

    return {
        "root_y_mm": root, "load_y_mm": end, "bolt_y_mm": by,
        "overlap_mm": lap_end - tube_start,
        "edge_mm": min(by - tube_start, shoulder - by, lap_end - by) - radius,
        "cheeks_mm": [round(x, 4) for x in cheeks], "tenon_mm": round(tenon, 4),
        "stub": critical(stub, root, lap_end, (by,)),
        "collar": critical(tube, tube_start, shoulder, (by,)),
        "tube": critical(tube, shoulder, tube_end),
    }


def run_structural_mechanics(mount: dict | None) -> dict[str, Any]:
    print("\n=== [3/4] Running Classical Analytical Strength of Materials — Body & QSC (NOT FEA) ===")
    # Material properties (conservative engineering values for FDM Creality Hyper ABS & Grade 8.8 steel)
    sigma_y_abs_xy = 38.0  # MPa, Creality Hyper ABS in-plane tensile/yield (datasheet ~40-43 MPa, derated for FDM)
    sigma_y_abs_design = 35.0  # MPa, conservative bearing / in-plane design limit
    sigma_z_abs_layer = 20.0  # MPa, conservative FDM interlayer Z-bond limit (50-55% of XY)
    tau_abs_xy = 0.577 * sigma_y_abs_design  # ~20.2 MPa von Mises shear
    E_abs = 2100.0  # MPa (2.1 GPa)

    sigma_y_88 = 640.0  # MPa, ISO 898-1 Grade 8.8 bolt yield
    tau_y_88 = 0.577 * sigma_y_88  # 369.3 MPa shear yield
    E_steel = 210000.0  # MPa (210 GPa)

    load_cases = []
    properties = {}
    if mount:
        bolt_capacity = 2 * 14.2 * tau_y_88  # M5 tensile area, two shear planes
        cheeks = 2 * min(mount["cheeks_mm"])  # equal reactions, thinner cheek governs
        tenon = mount["tenon_mm"]
        arm = mount["load_y_mm"] - mount["root_y_mm"]
        properties = {
            "M5_double_shear_capacity_N": round(bolt_capacity, 1),
            "cheeks_net_bearing_area_mm2": 5 * cheeks,
            "tenon_bearing_area_mm2": 5 * tenon,
            "buttstock_lever_arm_mm": round(arm, 3),
        }
        for force in (50.0, 150.0, 300.0):
            moment = force * arm
            # Envelope assumption: assign the full reaction of the socket couple to M5.
            # Actual contact length and load sharing depend on fit and deformation.
            reaction = moment / mount["overlap_mm"]
            bending = {part: force * mount[part]["MPa_per_N"] for part in ("stub", "collar", "tube")}
            limits = {
                "Срез M5": bolt_capacity / reaction,
                "Смятие щёк": sigma_y_abs_design * 5 * cheeks / reaction,
                "Смятие шипа": sigma_y_abs_design * 5 * tenon / reaction,
                "Выкалывание края": tau_abs_xy * 2 * min(cheeks, tenon) * mount["edge_mm"] / reaction,
                "Хвостовик": sigma_z_abs_layer / bending["stub"],
                "Воротник": sigma_z_abs_layer / bending["collar"],
                "Труба": sigma_z_abs_layer / bending["tube"],
            }
            mode = min(limits, key=limits.get)
            minimum = limits[mode]
            load_cases.append({
                "load_N": force, "moment_Nm": round(moment / 1000, 2),
                "bolt_load_N": round(reaction, 1),
                "required_couple_arm_mm": round(moment / (sigma_y_abs_design * 5 * min(cheeks, tenon)), 3),
                "bolt_double_shear_SF": round(limits["Срез M5"], 3),
                "abs_bearing_cheeks_SF": round(limits["Смятие щёк"], 3),
                "abs_bearing_tenon_SF": round(limits["Смятие шипа"], 3),
                "abs_tearout_SF": round(limits["Выкалывание края"], 3),
                "stub_bending_SF_XY": round(sigma_y_abs_xy / bending["stub"], 3),
                "stub_bending_SF_Z": round(limits["Хвостовик"], 3),
                "collar_bending_SF_Z": round(limits["Воротник"], 3),
                "tube_bending_SF_Z": round(limits["Труба"], 3),
                "bending_MPa": {k: round(v, 3) for k, v in bending.items()},
                "gt33_tail_load_N": None,
                "governing_mode": mode, "min_sf": round(minimum, 3), "below_unity": minimum < 1,
            })
            print(f"  {force:g} N: minimum SF={minimum:.3f} ({mode}); tail contact not modelled")

    # Upper Receiver + Handguard Bending Rigidity WITH vs WITHOUT M6 Steel Spine Rod (Z=+25 mm)
    # Approximate hollow rectangular/octagonal ABS handguard + upper cross-section:
    # Outer ~40 x 52 mm, wall ~4.5 mm -> I_abs ≈ (40*52^3 - 31*43^3)/12 = 2.63e5 mm^4
    I_abs_hg = (40.0 * 52.0**3 - 31.0 * 43.0**3) / 12.0  # 263,400 mm^4
    EI_abs_only = E_abs * I_abs_hg  # N*mm^2

    # Steel M6 threaded rod (minor/stress area A_s = 20.1 mm^2, centered at Z=+25 mm above neutral axis of handguard ~Z=+2 mm -> d_z = 23 mm)
    # Note: In composite action under pretensioned M6 compression, steel rod resists tension at top flange with effective
    # composite stiffness boost (accounting for ~60% shear-transfer efficiency across printed ABS interfaces -> k_comp = 0.60):
    A_m6 = 20.1  # mm^2 (M6 stress area)
    I_m6_own = math.pi / 64.0 * (5.06**4)  # ~32 mm^4
    d_z_m6 = 23.0  # mm lever arm from section centroid to M6 spine
    eta_comp = 0.60  # conservative composite shear-transfer efficiency in FDM ABS assembly
    EI_m6_added = E_steel * (I_m6_own + eta_comp * A_m6 * d_z_m6**2)
    EI_composite = EI_abs_only + EI_m6_added
    stiffness_gain = EI_composite / EI_abs_only

    # Cantilever tip deflection & angular slope under F_tip = 20 N (~2 kgf bipod/sling load)
    F_tip = 20.0
    rigidity = {}
    for cfg_name, L_hg in [("Forest_M4_Handguard_200mm", 200.0), ("DMR_Handguard_330mm", 330.0)]:
        delta_abs = (F_tip * L_hg**3) / (3.0 * EI_abs_only)
        delta_comp = (F_tip * L_hg**3) / (3.0 * EI_composite)
        theta_abs_rad = (F_tip * L_hg**2) / (2.0 * EI_abs_only)
        theta_comp_rad = (F_tip * L_hg**2) / (2.0 * EI_composite)
        # Optical/barrel angular shift in MOA (1 rad = 3437.75 MOA) & cm @ 50 m
        moa_abs = theta_abs_rad * 3437.75
        moa_comp = theta_comp_rad * 3437.75
        rigidity[cfg_name] = {
            "length_mm": L_hg,
            "load_N": F_tip,
            "tip_deflection_ABS_only_mm": round(delta_abs, 3),
            "tip_deflection_with_M6_mm": round(delta_comp, 3),
            "slope_ABS_only_MOA": round(moa_abs, 2),
            "slope_with_M6_MOA": round(moa_comp, 2),
            "shift_at_50m_ABS_only_mm": round(theta_abs_rad * 50000.0, 1),
            "shift_at_50m_with_M6_mm": round(theta_comp_rad * 50000.0, 1),
        }
        print(
            f"  [Stiffness {cfg_name}] δ(20N): ABS={delta_abs:.2f} mm -> M6-rod={delta_comp:.2f} mm ({stiffness_gain:.1f}x stiffer!) | 50m shift: {theta_abs_rad*50000:.0f} -> {theta_comp_rad*50000:.0f} mm"
        )

    return {
        "disclaimer": "Classical analytical mechanics of materials (closed-form beam, bearing, and shear equations) — NOT finite element analysis (FEA).",
        "materials": {
            "Creality_Hyper_ABS": {
                "sigma_y_XY_MPa": sigma_y_abs_xy,
                "sigma_design_MPa": sigma_y_abs_design,
                "sigma_Z_interlayer_MPa": sigma_z_abs_layer,
                "E_MPa": E_abs,
            },
            "Steel_Grade_8_8": {"sigma_y_MPa": sigma_y_88, "tau_y_MPa": round(tau_y_88, 1), "E_MPa": E_steel},
        },
        "section_properties": {**properties, "upper_M6_stiffness_gain_x": round(stiffness_gain, 2)},
        "mount_status": "CALCULATED" if mount else "SKIP",
        "load_cases": load_cases,
        "upper_rigidity": rigidity,
    }


# ==============================================================================
# MODULE 4: ANALYTICAL IMPACT & FATIGUE STRENGTH OF GEARBOX SHELL (NOT FEA)
# ==============================================================================
def measure_ldx_critical_section(up: manifold3d.Manifold) -> dict:
    """Approximate two bridges from a 0.4 mm reference slice, not the physical GT3.3."""
    dy = 0.4
    section = {"source": "CALCULATED · LDX GLB · Y = 49 mm"}
    for side, z in (("top", 0), ("bot", -30)):
        slab = manifold3d.Manifold.cube([40, dy, 30]).translate([-20, 49 - dy / 2, z])
        cut = up ^ slab
        if cut.status() != manifold3d.Error.NoError or cut.is_empty() or not cut.volume() > 0:
            raise ValueError(f"Invalid LDX section: {side}")
        bounds = cut.bounding_box()
        section[f"A_{side}_bridge_mm2"] = round(cut.volume() / dy, 3)
        section[f"z_{side}_centroid_mm"] = round((bounds[2] + bounds[5]) / 2, 3)
        section[f"h_{side}_mm"] = round(bounds[5] - bounds[2], 3)
        if side == "top":
            section["z_window_corner_mm"] = round(bounds[2], 3)
    section["A_total_mm2"] = section["A_top_bridge_mm2"] + section["A_bot_bridge_mm2"]
    return section


def run_gearbox_strength_suite(sec: dict | None) -> dict[str, Any]:
    print("\n=== [4/4] Analytical impact scenarios, not fatigue tests ===")
    if sec is None:
        return {"status": "SKIP", "reason": "No valid reference section", "spring_cases": []}

    # Material properties (ASM / MMPDS for 7075-T651 CNC vs standard die-cast ZnAl / ADC12 V2 silumin)
    mat_7075 = {
        "name": "7075-T651 CNC (GT3.3 PRO)",
        "sigma_y_MPa": 480.0,
        "sigma_u_MPa": 560.0,
        "sigma_e_R_minus1_MPa": 159.0,
    }
    mat_znal = {"name": "ZnAl reference", "sigma_y_MPa": 180.0, "sigma_u_MPa": 240.0, "sigma_e_R_minus1_MPa": 48.0}

    # Goodman pulsating-tension (R = 0: 0 -> sigma_max -> 0) endurance peak limit at 10^7 cycles:
    # sigma_a = sigma_m = sigma_max / 2  =>  sigma_max_allow = 2 / (1/Se + 1/Su)
    lim_fat_7075 = 2.0 / (1.0 / mat_7075["sigma_e_R_minus1_MPa"] + 1.0 / mat_7075["sigma_u_MPa"])  # 247.7 MPa
    lim_fat_znal = 2.0 / (1.0 / mat_znal["sigma_e_R_minus1_MPa"] + 1.0 / mat_znal["sigma_u_MPa"])  #  80.0 MPa
    mat_7075["sigma_fatigue_R0_1e7_MPa"] = round(lim_fat_7075, 1)
    mat_znal["sigma_fatigue_R0_1e7_MPa"] = round(lim_fat_znal, 1)

    # Exact eccentric axial + bending stress at the top-front cylinder window corner of LDX.stp:
    # Because A_top (18.9 mm^2) < A_bot (60.9 mm^2), the section neutral axis z_c lies BELOW cylinder centerline Z=0!
    # Forward impact at Z=0 produces BOTH axial tension F/A_tot AND eccentric hogging moment M = F * |z_c|
    # that loads the TOP window corner in maximum tension (the exact failure mode of cast V2 shells!).
    a_t = sec["A_top_bridge_mm2"]
    a_b = sec["A_bot_bridge_mm2"]
    a_tot = a_t + a_b
    z_t = sec["z_top_centroid_mm"]
    z_b = sec["z_bot_centroid_mm"]
    z_c = (a_t * z_t + a_b * z_b) / a_tot
    h_t, h_b = sec["h_top_mm"], sec["h_bot_mm"]
    i_x = (a_t * (z_t - z_c) ** 2 + a_t * h_t**2 / 12.0) + (a_b * (z_b - z_c) ** 2 + a_b * h_b**2 / 12.0)
    e_ecc = abs(0.0 - z_c)
    sigma_nom_per_kN = 1000.0 * (1.0 / a_tot + e_ecc * (sec["z_window_corner_mm"] - z_c) / i_x)  # MPa / kN

    # Peterson geometric stress concentration factor K_t at cylinder window front corner:
    #   GT3.3 PRO CNC: radiused milled corner R = 1.5-2.0 mm -> K_t = 1.65
    #   Cast ZnAl V2:  sharp cast corner R <= 0.4 mm + porosity + ~15% thinner top bridge -> K_t = 2.85, area_factor = 1.15
    kt_cnc = 1.65
    kt_cast = 2.85
    cast_section_factor = 1.15

    # Elastomer cylinder-head damper pad contact stiffness (annular OD=22 mm, ID=8 mm -> A_pad = 329.9 mm^2):
    #   Constrained rubber modulus E_c = E_0 * (1 + 1.5 * S^2), S = (OD - ID)/(4*h)
    a_pad = math.pi / 4.0 * (22.0**2 - 8.0**2)

    def pad_k(h_mm: float, e0_mpa: float) -> tuple[float, float]:
        s_fac = (22.0 - 8.0) / (4.0 * h_mm)
        e_eff = min(e0_mpa * (1.0 + 1.5 * s_fac * s_fac), 110.0)
        return (e_eff * a_pad / h_mm) * 1000.0, e_eff

    k_pad_ldx, e_pad_ldx = pad_k(2.0, 6.5)  # POM LDX thin pad ~2.0 mm (k ≈ 6.00 MN/m)
    k_pad_shs, e_pad_shs = pad_k(3.5, 5.5)  # SHS Silent thick conical pad ~3.5 mm (k ≈ 1.30 MN/m)

    def calc_peak_force(
        v_imp: float, m_p: float, k_p: float, k_struct: float, f_sp: float, f_gas: float, h_mm: float
    ) -> tuple[float, float]:
        k_eff = (k_p * k_struct) / (k_p + k_struct)
        f_dyn = 0.85 * v_imp * math.sqrt(m_p * k_eff)  # 0.85 viscoelastic rubber damping factor
        delta_mm = (f_dyn / k_p) * 1e3
        if delta_mm > 0.55 * h_mm:
            stiff = 1.0 + 1.2 * ((delta_mm / h_mm) - 0.55)
            f_dyn *= stiff
            delta_mm = min(0.75 * h_mm, delta_mm / math.sqrt(stiff))
        return f_dyn + f_sp + f_gas, delta_mm

    # Calibrate 5 springs on identical 363 mm + Type 0 @ 0.20 g M-rating baseline:
    spring_targets = [
        ("M118_Stock", 1.39),
        ("M130", 1.69),
        ("M140", 1.96),
        ("M150", 2.25),
        ("M160", 2.56),
    ]
    m_p_eval = 0.022  # 22 g stock/UMBRAL POM piston assembly
    a_bayo_shear, a_bayo_bear = 33.0, 22.0  # 2 intact 3.0 mm rear QSC bayonet lugs
    a_seat_9mm, a_seat_8mm = 45.0, 32.0  # 2*9*2.5 mm^2 (GT3.3) vs 2*8*2.0 mm^2 (cast V2)
    tau_y_7075 = mat_7075["sigma_y_MPa"] / math.sqrt(3.0)
    tau_y_znal = mat_znal["sigma_y_MPa"] / math.sqrt(3.0)

    spring_cases = []
    for s_name, e_ref in spring_targets:
        k_sp = calibrate_spring(e_ref)
        f_cock = k_sp * (PRELOAD + STROKE)
        live = simulate_shot_1d(k_sp, L_COMP_TYPE0, 0.363, 0.32e-3, impact_mass=m_p_eval)
        dry = simulate_shot_1d(k_sp, L_COMP_TYPE0, 0.363, 0.32e-3, impact_mass=m_p_eval, dry=True)

        modes_out = {}
        for mode_name, imp in [("live_032g", live), ("dry_fire", dry)]:
            pads_out = {}
            for pad_key, k_p, h_p, k_st in [
                ("POM_LDX_2mm", k_pad_ldx, 2.0, 45e6),
                ("SHS_Silent_35mm", k_pad_shs, 3.5, 75e6),
            ]:
                f_pk, d_mm = calc_peak_force(
                    imp["v_impact_ms"], m_p_eval, k_p, k_st, imp["f_spring_impact_N"], imp["f_gas_impact_N"], h_p
                )
                f_kn = f_pk / 1000.0
                sig_7075 = kt_cnc * sigma_nom_per_kN * f_kn
                sig_znal = kt_cast * cast_section_factor * sigma_nom_per_kN * f_kn
                pads_out[pad_key] = {
                    "peak_impact_force_N": round(f_pk, 0),
                    "pad_compression_mm": round(d_mm, 2),
                    "sigma_7075_MPa": round(sig_7075, 1),
                    "SF_yield_7075": round(mat_7075["sigma_y_MPa"] / sig_7075, 2),
                    "SF_fatigue_1e7_7075": round(lim_fat_7075 / sig_7075, 2),
                    "sigma_ZnAl_MPa": round(sig_znal, 1),
                    "SF_yield_ZnAl": round(mat_znal["sigma_y_MPa"] / sig_znal, 2),
                    "SF_fatigue_1e7_ZnAl": round(lim_fat_znal / sig_znal, 2),
                }
            modes_out[mode_name] = {"impact_1d": imp, "pads": pads_out}

        # Rear QSC bayonet (1.5x dynamic snap factor) & 9mm vs 8mm sector-gear bushing seat
        f_bayo = 1.5 * f_cock
        sf_bayo_7075 = min(tau_y_7075 / (f_bayo / a_bayo_shear), mat_7075["sigma_y_MPa"] / (f_bayo / a_bayo_bear))
        sf_bayo_znal = min(tau_y_znal / (f_bayo / a_bayo_shear), mat_znal["sigma_y_MPa"] / (f_bayo / a_bayo_bear))
        f_rad_pk = 3.3 * f_cock  # peak radial sector-gear shaft load during rapid semi / active brake
        sig_seat_9 = f_rad_pk / a_seat_9mm
        sig_seat_8 = f_rad_pk / a_seat_8mm

        row = {
            "spring": s_name,
            "k_Nm": round(k_sp, 1),
            "F_cocked_N": round(f_cock, 1),
            "modes": modes_out,
            "bayonet_QSC": {
                "tau_shear_MPa": round(f_bayo / a_bayo_shear, 1),
                "SF_7075": round(sf_bayo_7075, 1),
                "SF_ZnAl": round(sf_bayo_znal, 1),
            },
            "bushing_seat": {
                "sigma_9mm_7075_MPa": round(sig_seat_9, 1),
                "SF_oval_9mm_7075": round((0.35 * mat_7075["sigma_y_MPa"]) / sig_seat_9, 1),
                "sigma_8mm_ZnAl_MPa": round(sig_seat_8, 1),
                "SF_oval_8mm_ZnAl": round((0.35 * mat_znal["sigma_y_MPa"]) / sig_seat_8, 1),
            },
        }
        spring_cases.append(row)

        p_l = modes_out["live_032g"]["pads"]["POM_LDX_2mm"]
        p_d = modes_out["dry_fire"]["pads"]["POM_LDX_2mm"]
        p_ds = modes_out["dry_fire"]["pads"]["SHS_Silent_35mm"]
        print(
            f"  [{s_name:10s} | F_c={f_cock:5.1f}N] LIVE(POM): v={live['v_impact_ms']:4.1f}m/s F={p_l['peak_impact_force_N']/1e3:.2f}kN -> "
            f"7075 SF_fat={p_l['SF_fatigue_1e7_7075']:.2f}x vs ZnAl={p_l['SF_fatigue_1e7_ZnAl']:.2f}x | "
            f"DRY(POM): v={dry['v_impact_ms']:4.1f}m/s F={p_d['peak_impact_force_N']/1e3:.2f}kN -> "
            f"7075 SF_fat={p_d['SF_fatigue_1e7_7075']:.2f}x (SHS_Sil {p_ds['SF_fatigue_1e7_7075']:.2f}x) vs ZnAl={p_d['SF_fatigue_1e7_ZnAl']:.2f}x"
        )

    return {
        "status": "CALCULATED",
        "piston_mass_g": m_p_eval * 1e3,
        "disclaimer": "Assumed material properties, damping, stress factors and pulses. Not a service life estimate or FEA.",
        "section_geometry": {
            **sec,
            "neutral_axis_z_c_mm": round(z_c, 2),
            "section_I_x_mm4": round(i_x, 0),
            "eccentricity_mm": round(e_ecc, 2),
            "nominal_top_corner_MPa_per_kN": round(sigma_nom_per_kN, 2),
            "Kt_CNC_7075": kt_cnc,
            "Kt_Cast_ZnAl": kt_cast,
        },
        "damper_pads": {
            "POM_LDX_2mm": {
                "thickness_mm": 2.0,
                "E_eff_MPa": round(e_pad_ldx, 1),
                "k_MN_per_m": round(k_pad_ldx / 1e6, 2),
            },
            "SHS_Silent_35mm": {
                "thickness_mm": 3.5,
                "E_eff_MPa": round(e_pad_shs, 1),
                "k_MN_per_m": round(k_pad_shs / 1e6, 2),
            },
        },
        "materials": {"CNC_7075_T651": mat_7075, "Cast_ZnAl": mat_znal},
        "spring_cases": spring_cases,
    }


def assessment(kin: dict, ball: dict, body: dict, gb: dict) -> dict:
    statuses = [kin["mesh_status"], kin["cad_status"], kin["assembly_match"]]
    if "FAIL" in statuses:
        status = "FAIL"
    elif "SKIP" in statuses or "UNVERIFIED" in statuses or gb["status"] == "SKIP" or not body["load_cases"]:
        status = "INCOMPLETE"
    else:
        status = "REVIEW"  # CAD and analytical scenarios do not constitute a physical test.
    return {
        "status": status,
        "prototype": "UNVERIFIED",
        "tail_contact": "UNVERIFIED",
        "feed_alignment": "UNVERIFIED",
        "timing_assumptions": "ASSUMED",
        "negative_margin_cases": sum(
            not c["closed_in_model"] for v in ball["timing"].values() for c in v["cases"]
        ),
        "body_below_unity_N": [l["load_N"] for l in body["load_cases"] if l["below_unity"]],
        "exit_code": {"FAIL": 1, "INCOMPLETE": 2, "REVIEW": 0}[status],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glb", help="Explicit GLB path (no fallback)")
    parser.add_argument("--stl-dir", help="Directory with the five modified body STLs")
    parser.add_argument("--out-dir", help="Output directory for JSON, offline replay, chart and report")
    parser.add_argument("--report", type=Path, help="Override Markdown report path")
    args = parser.parse_args()
    paths = resolve_paths(args.glb, args.stl_dir, args.out_dir)
    kin = run_3d_kinematic_suite(paths["glb_path"], paths["stl_dir"])
    ball = run_ballistics_suite()
    body = run_structural_mechanics(kin.get("mount"))
    gb = run_gearbox_strength_suite(kin.get("section"))
    audit = assessment(kin, ball, body, gb)
    data = {
        "assessment": audit,
        "ballistics": ball,
        "kinematics_3d": kin,
        "structural_mechanics": body,
        "gearbox_strength": gb,
    }
    out = paths["out_dir"]
    publish(data, out, args.report.resolve() if args.report else out / "simulation_report.md")
    print(
        f"\n{audit['status']} | STL {kin['mesh_status']} | GLB {kin['cad_status']} | "
        f"manifest {kin['assembly_match']} | physical tests: UNVERIFIED"
    )
    if "reason" in kin:
        print(kin["reason"])
    for row in kin["stl_audit"]:
        if not row["pass"]:
            print(row["file"], row["error"])
    return audit["exit_code"]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
