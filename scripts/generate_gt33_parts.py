#!/usr/bin/env python3
"""
Параметрический генератор стартовых STL-деталей для 3D-печатного бодика
классической лесной M4 (с перспективой DMR) на 7075 CNC сплит-гирбоксе
Chuangyan GT3.3 PRO (LDX, 9 мм) под принтер Flyingbear Ghost 6 (Zohan / Volcano 0.4).

Инженерный прототип Rev 2. STL строятся в номинале с проектными зазорами.
Отдельно оцениваются габариты при заданной компенсации XY и внешнем бриме.
Посадки, работу механизмов и реальные траектории принтера это не проверяет.

Генерируемые файлы (stl/calibration/ в публикации, stl/ в рабочем проекте; --out-dir):
  1. gt33_nose_bushing_15to12.stl          — основная центрирующая втулка Ø15→Ø12 мм (Nominal)
  2. gt33_nose_bushing_15to12_fit_kit.stl  — набор из 4 втулок посадки (H=1.20 мм: Ø15.0/15.5 → Ø12.0/11.5 мм)
  3. gt33_hopup_spacer_kit.stl             — набор 4 калибровочных шайб хоп-апа (0.5/1.0/1.5/2.0 мм)
  4. gt33_optical_selector_plate_white.stl — базовая белая оптическая селекторная планка под T238
  5. gt33_bench_test_stand.stl             — двухуровневый настольный стапель для GT3.3 + BCM MOD3
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import struct
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# =============================================================================
# 1. ПАРАМЕТРЫ ПРОЕКТА (править под реальные замеры штангелем!)
# =============================================================================

# ASSUMED: расчётное окно Ghost 6 + Zohan и сценарии OrcaSlicer, не профиль печати.
FBG6_SAFE_BOX_MM = (230.0, 190.0, 195.0)
BED_EPS_MM = 1e-4  # только численная погрешность STL float32
SHRINKAGE_XY = 0.995
BRIM_GAP_MM = 0.10
BRIMS_MM = (8, 10)

# --- Деталь 1: Центрирующая втулка морды GT3.3 (Ø15 мм -> Ø12 / Ø11.5 мм хоп-ап M4) ---
# ASSUMED: размеры для примерки. Проверить Ø и глубину выборки, шейку хопа и выступание.
BUSHING_NOMINAL_OD = 14.90
BUSHING_NOMINAL_ID = 12.15
BUSHING_HEIGHT = 1.20
BUSHING_CHAMFER = 0.20           # Фаска 45° на кромках (убирает слоновью ногу + заход хопа)
BUSHING_SEGMENTS = 128           # Гладкость окружности

# 4 варианта посадки для набора gt33_nose_bushing_15to12_fit_kit.stl (все H = 1.20 мм <= 1.3 мм):
#   1 насечка = 15.0->12.0 Nominal (базовая под контррасточку ~15.0 мм и хоп 12.0 мм)
#   2 насечки = 15.0->12.0 Loose   (свободная под 15.0 / 12.0 мм при небольшом переливе)
#   3 насечки = 15.5->12.0 WideCB  (если по Замеру №2 контррасточка D_cb ~15.5–15.6 мм)
#   4 насечки = 15.0->11.5 Narrow  (под узкую Ø11.5 мм шейку части роторных камер M4)
BUSHING_FIT_VARIANTS = [
    ("15.0_12.0_Nominal", 14.90, 12.15, 1),
    ("15.0_12.0_Loose",   14.80, 12.25, 2),
    ("15.5_12.0_WideCB",  15.40, 12.15, 3),
    ("15.0_11.5_Narrow",  14.90, 11.65, 4),
]

# --- Деталь 2: Калибровочные шайбы зазора между мордой GT3.3 и камерой хоп-апа ---
SPACER_OD = 19.00                # Наружный Ø шайб (садится на плоский торец морды GT3.3)
SPACER_ID = 12.40                # Внутренний Ø (свободно проходит над Ø12 мм шейкой и ноззлом)
SPACER_THICKNESSES = [0.50, 1.00, 1.50, 2.00]  # 1/2/3/4 насечки на внешнем ободе
SPACER_CHAMFER = 0.15            # Небольшая фаска для шайб >= 1.0 мм
SPACER_SEGMENTS = 128

# --- Деталь 3: Белая оптическая селекторная планка под T238 (сверить с UMBRAL MP2!) ---
# ВНИМАНИЕ: Снимите контрольные размеры со своей стальной планки UMBRAL MP2 штангелем!
# Если длина, окно кулачка или паз отсекателя отличаются > 0.3 мм, поправьте константы ниже.
SEL_LENGTH = 73.0                # Полная длина планки V2 (стандарт 72–74 мм)
SEL_THICKNESS = 1.80             # Толщина планки (стандарт 1.5–2.0 мм; ~9 слоёв по 0.20 мм)
SEL_BODY_HEIGHT = 13.5           # Базовая высота шины
SEL_OPTICAL_HEIGHT = 15.5        # Высота сплошной белой зоны отражения над датчиком T238
SEL_REAR_STEP_X = 8.0            # Длина заднего ступенчатого хвостика
SEL_REAR_STEP_Y = 2.5            # Подъём нижней кромки заднего хвостика
SEL_CAM_X0 = 25.0                # Начало нижнего выреза под кулачок переводчика огня
SEL_CAM_X1 = 36.0                # Конец нижнего выреза (ширина 11.0 мм)
SEL_CAM_DEPTH = 4.8              # Глубина выреза под кулачок переводчика
SEL_SLOT_X0 = 42.0               # Начало продольного паза отсекателя/предохранителя
SEL_SLOT_X1 = 58.0               # Конец паза (длина 16.0 мм)
SEL_SLOT_Y0 = 5.0                # Нижняя граница паза
SEL_SLOT_Y1 = 8.6                # Верхняя граница паза (высота 3.6 мм)
SEL_NOSE_START_X = 64.0          # Начало сужающегося переднего носика

# --- Деталь 4: Двухуровневый настольный стапель для сплит-гирбокса GT3.3 + BCM MOD3 ---
STAND_LENGTH = 170.0             # Общая длина основания (X: -85..+85 мм)
STAND_WIDTH = 76.0               # Общая ширина основания (Y: -38..+38 мм)
STAND_BASE_H = 6.0               # Толщина плиты основания (лёгкая и жёсткая, ~75–90 г PLA+)
STAND_BOTTOM_CHAMFER = 1.0       # Фаска 45° по нижнему периметру (без слоновьей ноги)
STAND_SLOT_W = 27.6              # Ширина паза люлек под CNC-стенки GT3.3 (26.0–26.8 мм + зазор)
STAND_LOW_SEAT_Z = 45.0          # Высота нижней люльки (голый GT3.3 для шимминга без рукояти)
STAND_LOW_TOP_Z = 57.0           # Верх щёк нижней люльки
STAND_HIGH_SEAT_Z = 138.0        # Высота верхней люльки (GT3.3 с прикрученной рукоятью BCM MOD3)
STAND_HIGH_TOP_Z = 152.0         # Полная высота стапеля (с большим запасом < 195 мм Ghost 6)


# =============================================================================
# 2. ГЕОМЕТРИЧЕСКОЕ ЯДРО
# =============================================================================

class Mesh:
    """Простой замкнутый треугольный меш (vertices: Nx3 float64, faces: Mx3 int64)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Mesh":
        offset = np.array([dx, dy, dz], dtype=np.float64)
        return Mesh(self.vertices + offset, self.faces.copy())

    @staticmethod
    def combine(meshes: List["Mesh"]) -> "Mesh":
        verts_list = []
        faces_list = []
        v_offset = 0
        for m in meshes:
            verts_list.append(m.vertices)
            faces_list.append(m.faces + v_offset)
            v_offset += len(m.vertices)
        return Mesh(np.vstack(verts_list), np.vstack(faces_list))


def build_notched_ring(
    od: float,
    id_: float,
    height: float,
    chamfer: float = 0.0,
    segments: int = 128,
    notch_count: int = 0,
    notch_depth: float = 0.55,
    notch_half_angle_deg: float = 3.5,
    flange_od: Optional[float] = None,
    flange_h: float = 0.0,
) -> Mesh:
    """
    Строит тело вращения (втулку или шайбу) с фасками 45°
    и опциональными V-насечками на внешнем ободе для быстрой маркировки размера.
    """
    r_out = od / 2.0
    r_in = id_ / 2.0
    if r_out <= r_in + 0.2:
        raise ValueError(f"Слишком тонкая стенка кольца: OD={od}, ID={id_}")

    c = min(chamfer, height * 0.30, (r_out - r_in) * 0.30)

    # Замкнутый 2D-профиль в плоскости (r, z) строго против часовой стрелки (CCW),
    # чтобы нормали v_theta x v_profile смотрели строго НАРУЖУ.
    # Формат: (r, z, is_outer_notched)
    profile: List[Tuple[float, float, bool]] = []
    if flange_od is not None and flange_h > 0.0:
        rf = flange_od / 2.0
        cf = min(c, flange_h * 0.35)
        if cf > 1e-4:
            profile.append((rf - cf, 0.0, False))
            profile.append((rf, cf, True))
            profile.append((rf, flange_h, True))
        else:
            profile.append((rf, 0.0, True))
            profile.append((rf, flange_h, True))
        profile.append((r_out, flange_h, False))
        if c > 1e-4:
            profile.append((r_out, height - c, False))
            profile.append((r_out - c, height, False))
            profile.append((r_in + c, height, False))
            profile.append((r_in, height - c, False))
            profile.append((r_in, c, False))
            profile.append((r_in + c, 0.0, False))
        else:
            profile.append((r_out, height, False))
            profile.append((r_in, height, False))
            profile.append((r_in, 0.0, False))
    else:
        if c > 1e-4:
            profile.append((r_out - c, 0.0, False))
            profile.append((r_out, c, True))
            profile.append((r_out, height - c, True))
            profile.append((r_out - c, height, False))
            profile.append((r_in + c, height, False))
            profile.append((r_in, height - c, False))
            profile.append((r_in, c, False))
            profile.append((r_in + c, 0.0, False))
        else:
            profile.append((r_out, 0.0, True))
            profile.append((r_out, height, True))
            profile.append((r_in, height, False))
            profile.append((r_in, 0.0, False))

    m = len(profile)
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)

    # Вычисляем глубину V-насечек по углу theta (кластер вокруг 45°, чтобы оси X/Y сохраняли точный OD!)
    notch_offsets = np.zeros(segments, dtype=np.float64)
    if notch_count > 0:
        half_rad = np.deg2rad(notch_half_angle_deg)
        spacing_deg = 15.0
        base_deg = 45.0
        centers_deg = [base_deg + (i - (notch_count - 1) / 2.0) * spacing_deg for i in range(notch_count)]
        for c_deg in centers_deg:
            c_rad = np.deg2rad(c_deg)
            diff = np.abs(np.arctan2(np.sin(angles - c_rad), np.cos(angles - c_rad)))
            mask = diff < half_rad
            notch_offsets[mask] = np.maximum(
                notch_offsets[mask],
                notch_depth * (1.0 - diff[mask] / half_rad),
            )

    vertices = np.zeros((segments * m, 3), dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    for j, (r_base, z_val, is_outer) in enumerate(profile):
        r_arr = np.full(segments, r_base, dtype=np.float64)
        if is_outer and notch_count > 0:
            r_arr = r_arr - notch_offsets
        idx = np.arange(segments) * m + j
        vertices[idx, 0] = r_arr * cos_a
        vertices[idx, 1] = r_arr * sin_a
        vertices[idx, 2] = z_val

    faces = np.zeros((segments * m * 2, 3), dtype=np.int64)
    f_idx = 0
    for k in range(segments):
        k_next = (k + 1) % segments
        for j in range(m):
            j_next = (j + 1) % m
            v00 = k * m + j
            v10 = k_next * m + j
            v11 = k_next * m + j_next
            v01 = k * m + j_next
            faces[f_idx] = (v00, v10, v11)
            faces[f_idx + 1] = (v00, v11, v01)
            f_idx += 2

    return Mesh(vertices, faces)


def build_hexgrid_solid(
    xs: List[float],
    ys: List[float],
    zs: List[float],
    solid: np.ndarray,
    deform_fn: Optional[Callable[[np.ndarray], None]] = None,
) -> Mesh:
    """
    Извлекает точную замкнутую граничную поверхность из структурированной
    гексаэдральной сетки (nx x ny x nz) с произвольной деформацией вершин
    (фаски 45°, скосы, косынки, самоподдерживающиеся арки).

    Соседние твёрдые ячейки разделяют общие вершины → нет T-стыков и щелей.
    """
    nx, ny, nz = solid.shape
    assert len(xs) == nx + 1 and len(ys) == ny + 1 and len(zs) == nz + 1

    # Построение сетки координат (nx+1, ny+1, nz+1, 3)
    X, Y, Z = np.meshgrid(
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(zs, dtype=np.float64),
        indexing="ij",
    )
    coords = np.stack([X, Y, Z], axis=-1)
    if deform_fn is not None:
        deform_fn(coords)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    quads: List[Tuple[int, int, int, int]] = []
    # Перебираем только твёрдые ячейки
    solid_indices = np.argwhere(solid)
    for i, j, k in solid_indices:
        # -X
        if i == 0 or not solid[i - 1, j, k]:
            quads.append((vid(i, j, k), vid(i, j, k + 1), vid(i, j + 1, k + 1), vid(i, j + 1, k)))
        # +X
        if i == nx - 1 or not solid[i + 1, j, k]:
            quads.append((vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i + 1, j + 1, k + 1), vid(i + 1, j, k + 1)))
        # -Y
        if j == 0 or not solid[i, j - 1, k]:
            quads.append((vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j, k + 1), vid(i, j, k + 1)))
        # +Y
        if j == ny - 1 or not solid[i, j + 1, k]:
            quads.append((vid(i, j + 1, k), vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1), vid(i + 1, j + 1, k)))
        # -Z
        if k == 0 or not solid[i, j, k - 1]:
            quads.append((vid(i, j, k), vid(i, j + 1, k), vid(i + 1, j + 1, k), vid(i + 1, j, k)))
        # +Z
        if k == nz - 1 or not solid[i, j, k + 1]:
            quads.append((vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j + 1, k + 1), vid(i, j + 1, k + 1)))

    all_verts = coords.reshape(-1, 3)
    raw_faces = np.empty((len(quads) * 2, 3), dtype=np.int64)
    for idx, (a, b, c, d) in enumerate(quads):
        # Проверяем, что оба треугольника квада согласованы (нет сложения/переворота квада!)
        va, vb, vc, vd = all_verts[a], all_verts[b], all_verts[c], all_verts[d]
        n1 = np.cross(vb - va, vc - va)
        n2 = np.cross(vc - va, vd - va)
        l1 = np.linalg.norm(n1)
        l2 = np.linalg.norm(n2)
        if l1 > 1e-9 and l2 > 1e-9:
            cos_ang = float(np.dot(n1, n2) / (l1 * l2))
            if cos_ang < 0.1:
                raise ValueError(
                    f"Сложенный/перевёрнутый квад в build_hexgrid_solid! cos={cos_ang:.3f}, "
                    f"verts={[va.tolist(), vb.tolist(), vc.tolist(), vd.tolist()]}"
                )
        raw_faces[2 * idx] = (a, b, c)
        raw_faces[2 * idx + 1] = (a, c, d)

    # Удаляем неиспользуемые вершины и переиндексируем компактно
    used_verts, inverse = np.unique(raw_faces.ravel(), return_inverse=True)
    compact_verts = all_verts[used_verts]
    compact_faces = inverse.reshape(-1, 3)

    # Убираем вырожденные треугольники нулевой площади (если при деформации ребро схлопнулось)
    v0 = compact_verts[compact_faces[:, 0]]
    v1 = compact_verts[compact_faces[:, 1]]
    v2 = compact_verts[compact_faces[:, 2]]
    areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid_mask = areas2 > 1e-9
    compact_faces = compact_faces[valid_mask]

    return Mesh(compact_verts, compact_faces)


# =============================================================================
# 3. КОНСТРУКТОРЫ 4 СТАРТОВЫХ ДЕТАЛЕЙ (+ НАБОР ПОСАДОК ВТУЛКИ)
# =============================================================================

def make_nose_bushing_nominal() -> Mesh:
    """Основная примерочная втулка Ø15 → Ø12 мм."""
    return build_notched_ring(
        od=BUSHING_NOMINAL_OD,
        id_=BUSHING_NOMINAL_ID,
        height=BUSHING_HEIGHT,
        chamfer=BUSHING_CHAMFER,
        segments=BUSHING_SEGMENTS,
        notch_count=0,
    )


def make_nose_bushing_fit_kit() -> Mesh:
    """Набор из 4 втулок (Nominal / Loose / WideCB / Narrow) в сетке 2×2."""
    parts = []
    grid_positions = [(-10.0, -10.0), (10.0, -10.0), (-10.0, 10.0), (10.0, 10.0)]
    for (_name, od, id_, notches), (gx, gy) in zip(BUSHING_FIT_VARIANTS, grid_positions):
        ring = build_notched_ring(
            od=od,
            id_=id_,
            height=BUSHING_HEIGHT,
            chamfer=BUSHING_CHAMFER,
            segments=BUSHING_SEGMENTS,
            notch_count=notches,
            notch_depth=0.45,
            notch_half_angle_deg=3.5,
        )
        parts.append(ring.translate(dx=gx, dy=gy, dz=0.0))
    return Mesh.combine(parts)


def make_hopup_spacer_kit() -> Mesh:
    """Набор 4 калибровочных шайб хоп-апа (0.5 / 1.0 / 1.5 / 2.0 мм) в сетке 2×2."""
    parts = []
    grid_positions = [(-12.0, -12.0), (12.0, -12.0), (-12.0, 12.0), (12.0, 12.0)]
    for idx, (thick, (gx, gy)) in enumerate(zip(SPACER_THICKNESSES, grid_positions)):
        chamf = SPACER_CHAMFER if thick >= 1.0 else 0.0
        ring = build_notched_ring(
            od=SPACER_OD,
            id_=SPACER_ID,
            height=thick,
            chamfer=chamf,
            segments=SPACER_SEGMENTS,
            notch_count=idx + 1,  # 1=0.5 мм, 2=1.0 мм, 3=1.5 мм, 4=2.0 мм
            notch_depth=0.55,
            notch_half_angle_deg=3.5,
        )
        parts.append(ring.translate(dx=gx, dy=gy, dz=0.0))
    return Mesh.combine(parts)


def make_optical_selector_plate_white() -> Mesh:
    """
    Базовая параметрическая заготовка белой оптической селекторной планки V2 под T238
    (альтернатива чёрной стальной UMBRAL MP2; печатать плашмя из белого BambuLab PETG Basic).
    """
    xs = [
        0.0,
        SEL_REAR_STEP_X,
        SEL_CAM_X0,
        SEL_CAM_X1,
        SEL_SLOT_X0,
        SEL_SLOT_X1,
        SEL_NOSE_START_X,
        SEL_LENGTH,
    ]
    ys = [
        0.0,
        SEL_REAR_STEP_Y,
        SEL_CAM_DEPTH,
        SEL_SLOT_Y0,
        SEL_SLOT_Y1,
        SEL_BODY_HEIGHT,
        SEL_OPTICAL_HEIGHT,
    ]
    zs = [0.0, SEL_THICKNESS]

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    solid = np.zeros((nx, ny, nz), dtype=bool)

    # Индексы X:
    # 0: 0..8 (хвост), 1: 8..25 (задняя шина), 2: 25..36 (вырез кулачка + оптика),
    # 3: 36..42 (перемычка + оптика), 4: 42..58 (паз отсекателя + оптика),
    # 5: 58..64 (передняя шина), 6: 64..73 (скошенный передний носик)
    # Индексы Y:
    # 0: 0..2.5, 1: 2.5..4.8, 2: 4.8..5.0, 3: 5.0..8.6 (паз), 4: 8.6..13.5, 5: 13.5..15.5 (опт. полка)

    # 0: задний ступенчатый хвостик (Y: 2.5..13.5)
    solid[0, 1:5, 0] = True
    # 1: задняя шина (Y: 0..13.5)
    solid[1, 0:5, 0] = True
    # 2: зона кулачка селектора (снизу вырез до 4.8 мм, сверху белая оптическая полка до 15.5 мм)
    solid[2, 2:6, 0] = True
    # 3: перемычка с оптической полкой (Y: 0..15.5)
    solid[3, 0:6, 0] = True
    # 4: зона паза отсекателя (снизу 0..5.0, паз 5.0..8.6 пуст, сверху 8.6..15.5 сплошная белая зона)
    solid[4, 0:3, 0] = True
    solid[4, 4:6, 0] = True
    # 5: передняя шина (Y: 0..13.5)
    solid[5, 0:5, 0] = True
    # 6: передний сужающийся носик (Y: 2.5..13.5, плавно сужается к кончику)
    solid[6, 1:5, 0] = True

    def deform_nose(coords: np.ndarray) -> None:
        # Плавно сужаем передний носик на X = SEL_LENGTH (индекс ix = 7)
        # Верх (iy=5: 13.5 -> 10.5), низ (iy=1: 2.5 -> 4.0)
        coords[7, 5, :, 1] = 10.5
        coords[7, 4, :, 1] = 8.4
        coords[7, 3, :, 1] = 5.4
        coords[7, 2, :, 1] = 5.0
        coords[7, 1, :, 1] = 4.0

    return build_hexgrid_solid(xs, ys, zs, solid, deform_fn=deform_nose)


def make_bench_test_stand() -> Mesh:
    """
    Облегчённый ферменный двухуровневый настольный стапель для GT3.3 PRO (170 x 76 x 152 мм):
      - Режим 1 (шимминг/сборка без рукояти): моторный отсек GT3.3 ложится в задний карман,
        передняя часть корпуса ложится в нижнюю U-люльку (Z = 45 мм).
      - Режим 2 (с прикрученной рукоятью BCM MOD3 и 480-м мотором): подошва рукояти BCM MOD3
        фиксируется в том же заднем кармане (52 x 34 мм + сквозное окно под регулировочный
        винт мотора). Наклон ~18° и высота верхней U-люльки (Z = 138 мм) требуют примерки.
      - В боковых крыльях плиты — 2 лотка (44 x 13 x 3.6 мм) для шиммов, втулок 9 мм и винтов M3.
      - Расход пластика и необходимость поддержек проверить в слайсере.
    """
    half_l = STAND_LENGTH / 2.0      # 85.0
    half_w = STAND_WIDTH / 2.0       # 38.0
    slot_h = STAND_SLOT_W / 2.0      # 13.8 (ширина паза 27.6 мм)
    cheek_out = slot_h + 4.7         # 18.5 (толщина щеки 4.7 мм — ~10 линий периметра)
    buttress_y = 28.0                # Боковые 45° косынки опоры башни

    # Сетка по X (от хвоста -85 до носа +85)
    xs = [
        -half_l,   # 0: -85
        -81.0,     # 1: -81 (внешняя стенка кармана рукояти)
        -77.0,     # 2: -77 (начало кармана рукояти BCM MOD3)
        -63.0,     # 3: -63 (начало сквозного окна под винт мотора)
        -39.0,     # 4: -39 (конец сквозного окна под винт мотора)
        -25.0,     # 5: -25 (конец кармана рукояти; длина 52 мм)
        -21.0,     # 6: -21 (передняя стенка кармана рукояти)
        -16.0,     # 7: -16 (начало лотков и центрального выреза облегчения)
        18.0,      # 8: +18 (конец центрального выреза облегчения)
        26.0,      # 9: +26 (начало нижней U-люльки для голого GT3.3)
        28.0,      # 10: +28 (конец лотков под шиммы; длина 44 мм)
        40.0,      # 11: +40 (конец нижней U-люльки; длина 14 мм)
        56.0,      # 12: +56 (начало высокой ферменной башни)
        60.5,      # 13: +60.5 (начало 45° окон в башне; передняя/задняя стойки по 4.5 мм)
        71.5,      # 14: +71.5 (конец 45° окон в башне; пролёт 11 мм)
        76.0,      # 15: +76 (конец высокой башни; длина люльки 20 мм)
        80.5,      # 16: +80.5 (передний 45° подкос башни)
        half_l,    # 17: +85
    ]

    # Сетка по Y (симметрично от -38 до +38)
    ys = [
        -half_w,      # 0: -38.0
        -34.5,        # 1: -34.5 (внешний борт левого лотка)
        -buttress_y,  # 2: -28.0 (база боковой косынки)
        -21.5,        # 3: -21.5 (внутренний борт левого лотка / внешний край борта кармана)
        -cheek_out,   # 4: -18.5 (внешняя грань щеки люлек)
        -17.0,        # 5: -17.0 (внутренняя грань кармана рукояти; ширина 34 мм)
        -slot_h,      # 6: -13.8 (внутренняя грань U-люлек; ширина 27.6 мм)
        -9.5,         # 7: -9.5  (окно под винт мотора / арочный вырез нижней люльки; ширина 19 мм)
        9.5,          # 8: +9.5
        slot_h,       # 9: +13.8
        17.0,         # 10: +17.0
        cheek_out,    # 11: +18.5
        21.5,         # 12: +21.5
        buttress_y,   # 13: +28.0
        34.5,         # 14: +34.5
        half_w,       # 15: +38.0
    ]

    # Сетка по Z (от 0 до 152 мм)
    zs = [
        0.0,                   # 0: дно
        STAND_BOTTOM_CHAMFER,  # 1: 1.0 (верх нижней фаски 45°)
        2.4,                   # 2: 2.4 (дно лотков и кармана рукояти)
        STAND_BASE_H,          # 3: 6.0 (верх базовой плиты)
        16.5,                  # 4: 16.5 (начало заходной фаски кармана рукояти)
        18.0,                  # 5: 18.0 (верх борта кармана рукояти)
        28.0,                  # 6: 28.0 (верх косынок башни и свода нижней люльки)
        STAND_LOW_SEAT_Z,      # 7: 45.0 (опорная полка нижней люльки)
        55.0,                  # 8: 55.0 (начало заходной фаски нижней люльки)
        STAND_LOW_TOP_Z,       # 9: 57.0 (верх щёк нижней люльки)
        62.0,                  # 10: 62.0 (низ 2-го 45° окна башни)
        67.0,                  # 11: 67.0
        84.0,                  # 12: 84.0
        89.0,                  # 13: 89.0 (верх 2-го 45° окна башни)
        96.0,                  # 14: 96.0 (перемычка между окнами — 7 мм)
        101.0,                 # 15: 101.0 (низ 3-го 45° окна башни)
        120.0,                 # 16: 120.0
        125.0,                 # 17: 125.0 (верх 3-го 45° окна башни)
        STAND_HIGH_SEAT_Z,     # 18: 138.0 (опорная полка верхней люльки)
        150.0,                 # 19: 150.0 (начало заходной 45° фаски верхней люльки)
        STAND_HIGH_TOP_Z,      # 20: 152.0 (верх щёк верхней люльки)
    ]

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    solid = np.zeros((nx, ny, nz), dtype=bool)

    # 1. Плита основания (Z: 0..6.0 мм, слои kz = 0, 1, 2)
    solid[:, :, 0:3] = True

    # Карман рукояти BCM MOD3 (X: -77..-25 -> ix=2..4; Y: -17..+17 -> iy=5..9; Z: 2.4..6.0 -> kz=2)
    solid[2:5, 5:10, 2] = False
    # Сквозное окно в дне кармана под регулировочный винт мотора (X: -63..-39 -> ix=3; Y: -9.5..+9.5 -> iy=7)
    solid[3, 7, 0:2] = False
    # Центральное сквозное окно облегчения в плите (X: -16..+18 -> ix=7; Y: -13.8..+13.8 -> iy=6..8)
    solid[7, 6:9, 0:3] = False
    # Боковые облегчения крыльев у задней/передней трети (спереди X=+40..+56 -> ix=11, центр Y=-13.8..+13.8)
    solid[11, 6:9, 0:3] = False

    # Борт-обойма вокруг кармана рукояти (Z: 6.0..18.0 мм -> kz=3, 4; X: -81..-21 -> ix=1..5, Y: -21.5..+21.5 -> iy=3..11)
    solid[1:6, 3:12, 3:5] = True
    solid[2:5, 5:10, 3:5] = False

    # 2. Два лотка под шиммы, 9 мм втулки и винты M3 (X: -16..+28 -> ix=7..9; Z: 2.4..6.0 -> kz=2)
    solid[7:10, 1:3, 2] = False
    solid[7:10, 12:14, 2] = False

    # 3. Нижняя U-люлька для голого GT3.3 (X: +26..+40 -> ix=9, 10; Y: -18.5..+18.5 -> iy=4..10)
    solid[9:11, 4:11, 3:7] = True
    # Арочный вырез по центру нижней люльки (Y: -9.5..+9.5 -> iy=7, Z: 6..28 -> kz=3..5)
    solid[9:11, 7, 3:6] = False
    # Щёки нижней U-люльки (Z: 45..57 мм -> kz=7, 8)
    solid[9:11, 4:6, 7:9] = True
    solid[9:11, 9:11, 7:9] = True

    # 4. Высокая ферменная башня с верхней U-люлькой (X: +56..+76 -> ix=12..14; Y: -18.5..+18.5 -> iy=4..10)
    solid[12:15, 4:11, 3:18] = True
    # Три сквозных самоподдерживающихся 45° ферменных окна сквозь всю ширину Y (bodies=1!)
    solid[13, 4:11, 5:8] = False    # 1-е (нижнее) окно: Z = 18..55
    solid[13, 4:11, 10:13] = False  # 2-е (среднее) окно: Z = 62..89
    solid[13, 4:11, 14:17] = False  # 3-е (верхнее) окно: Z = 96..125

    # Передний силовой 45° подкос башни (X: +76..+80.5 -> ix=15; Z: 6..28 -> kz=3..5)
    solid[15, 4:11, 3:6] = True
    # Боковые 45° косынки башни (X: +56..+76 -> ix=12..14; Y: -28..-18.5 и +18.5..+28 -> iy=2..3 и 11..12; Z: 6..28)
    solid[12:15, 2:4, 3:6] = True
    solid[12:15, 11:13, 3:6] = True

    # Верхняя U-люлька (Z: 138..152 мм -> kz=18, 19; левая щека iy=4,5; правая щека iy=9,10)
    solid[12:15, 4:6, 18:20] = True
    solid[12:15, 9:11, 18:20] = True

    def deform_stand(coords: np.ndarray) -> None:
        # A. Нижняя фаска 45° по всему внешнему периметру основания (kz = 0, Z = 0)
        c = STAND_BOTTOM_CHAMFER
        coords[0, :, 0, 0] += c
        coords[-1, :, 0, 0] -= c
        coords[:, 0, 0, 1] += c
        coords[:, -1, 0, 1] -= c

        # B. Заходная фаска по верхнему внутреннему краю кармана рукояти (kz = 5, Z = 18)
        # Сдвиг строго 0.65 мм (< половины запаса 1.5 мм до iy=4/-18.5), чтобы все угловые квады
        # на Z = 18.0 оставались строго выпуклыми без перевёрнутых треугольников!
        coords[2, 5:11, 5, 0] -= 0.65
        coords[5, 5:11, 5, 0] += 0.65
        coords[2:6, 5, 5, 1] -= 0.65
        coords[2:6, 10, 5, 1] += 0.65

        # C. Плавный 45° скос переднего подкоса башни (ix=16, Z=28 -> к X=76.5)
        coords[16, 4:12, 6, 0] = 76.5
        coords[16, 4:12, 5, 0] = 78.0

        # D. Плавный 45° скос боковых косынок башни (iy=2 -> -19.2, iy=13 -> +19.2 на Z=28)
        coords[12:16, 2, 6, 1] = -cheek_out - 0.7
        coords[12:16, 3, 6, 1] = -cheek_out - 0.35
        coords[12:16, 12, 6, 1] = cheek_out + 0.35
        coords[12:16, 13, 6, 1] = cheek_out + 0.7
        coords[12:16, 2, 5, 1] = -23.0
        coords[12:16, 13, 5, 1] = 23.0

        # E. Самоподдерживающиеся 45° своды всех 3 сквозных окон башни (X: 60.5..71.5 -> сужение до 3 мм!)
        for kz_arch in (5, 8, 10, 13, 14, 17):
            coords[13, 4:12, kz_arch, 0] = 64.5
            coords[14, 4:12, kz_arch, 0] = 67.5

        # F. 45° свод выреза в нижней люльке (iy=7..8 -> сводим Y на Z=28)
        coords[9:12, 7, 6, 1] = -3.0
        coords[9:12, 8, 6, 1] = 3.0

        # G. Заходные 45° фаски на внутренних верхних кромках нижней и верхней U-люлек
        coords[9:12, 6, 9, 1] -= 1.5
        coords[9:12, 9, 9, 1] += 1.5
        coords[12:16, 6, 20, 1] -= 1.8
        coords[12:16, 9, 20, 1] += 1.8

    return build_hexgrid_solid(xs, ys, zs, solid, deform_fn=deform_stand)


# =============================================================================
# 4. ЗАПИСЬ БИНАРНОГО STL И СТРОГАЯ ИНЖЕНЕРНАЯ ВАЛИДАЦИЯ
# =============================================================================

def write_binary_stl(path: Path, mesh: Mesh, header_text: str) -> None:
    """Записывает чистый бинарный STL с пересчитанными единичными нормалями граней."""
    verts = mesh.vertices
    faces = mesh.faces
    tri_v = verts[faces]  # (M, 3, 3)

    e1 = tri_v[:, 1] - tri_v[:, 0]
    e2 = tri_v[:, 2] - tri_v[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    normals = normals / norms

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    records = np.zeros(len(faces), dtype=dtype)
    records["normal"] = normals.astype(np.float32)
    records["v0"] = tri_v[:, 0].astype(np.float32)
    records["v1"] = tri_v[:, 1].astype(np.float32)
    records["v2"] = tri_v[:, 2].astype(np.float32)
    records["attr"] = 0

    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        f.write(records.tobytes())


def _check_shells(tris: np.ndarray, name: str) -> tuple[int, float]:
    """Рёбра в точных координатах STL, один цикл вокруг вершины, объём каждой оболочки."""
    _, indices = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3).tolist()
    edges = {}
    for i, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) in edges:
                raise ValueError(f"{name}: повторное направленное ребро {u} → {v}")
            edges[u, v] = i
    if any((v, u) not in edges for u, v in edges):
        raise ValueError(f"{name}: открытая поверхность или несогласованный обход граней")

    # Обход граней по рёбрам. Суммарный положительный объём может скрыть вывернутую шайбу.
    visited = set()
    shells = 0
    total_volume6 = 0.0
    face_volume6 = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))
    for start in range(len(faces)):
        if start in visited:
            continue
        component = []
        stack = [start]
        visited.add(start)
        while stack:
            i = stack.pop()
            component.append(i)
            a, b, c = faces[i]
            for other in (edges[b, a], edges[c, b], edges[a, c]):
                if other not in visited:
                    visited.add(other)
                    stack.append(other)
        volume6 = float(face_volume6[component].sum())
        if not np.isfinite(volume6) or volume6 <= 0.0:
            raise ValueError(f"{name}: неположительный или некорректный объём оболочки {shells + 1}")
        total_volume6 += volume6
        shells += 1

    # Парность рёбер не исключает касание двух оболочек в одной вершине.
    seen = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) not in edges:
                continue
            if u in seen:
                raise ValueError(f"{name}: несколько несвязных вееров в вершине {u}")
            seen.add(u)
            while (u, v) in edges:
                face = faces[edges.pop((u, v))]
                v = face[(face.index(v) + 1) % 3]
    return shells, total_volume6 / 6.0


def validate_stl(path: Path, expected_bodies: Optional[int] = None) -> Dict[str, object]:
    """
    Читает записанный бинарный STL обратно с диска и проверяет:
      - корректность размера файла;
      - отсутствие NaN / Inf и вырожденных треугольников;
      - строгую замкнутость (watertight / 2-manifold edge pairing) и согласованность нормалей;
      - число оболочек, их знаковые объёмы и расчётную массу сплошного PLA;
      - габариты в мм и расчётную зону FB Ghost 6 + Zohan без поворота;
      - перекрёстную проверку через trimesh (если установлен).
    """
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"{path.name}: отсутствует заголовок STL")
    n_tris = struct.unpack_from("<I", raw, 80)[0]
    if n_tris == 0:
        raise ValueError(f"{path.name}: пустой STL")
    expected_size = 84 + n_tris * 50
    if len(raw) != expected_size:
        raise AssertionError(f"{path.name}: неверный размер STL ({len(raw)} vs {expected_size})")

    dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    rec = np.frombuffer(raw, dtype=dtype, offset=84)
    tris = rec["v"].astype(np.float64)  # (N, 3, 3)

    if not np.all(np.isfinite(tris)):
        raise AssertionError(f"{path.name}: найдены NaN/Inf в вершинах!")

    # Проверка вырожденных треугольников
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    min_area = float(np.min(areas))
    if min_area <= 1e-7:
        raise AssertionError(f"{path.name}: вырожденные треугольники (min_area={min_area})")

    tri_normals = cross / (2.0 * areas[:, None])
    if not np.allclose(rec["normal"], tri_normals, atol=1e-3, rtol=0.0):
        raise ValueError(f"{path.name}: нормали STL не совпадают с обходом граней")
    bodies, signed_vol = _check_shells(tris, path.name)
    if expected_bodies is not None and bodies != expected_bodies:
        raise ValueError(f"{path.name}: ожидалось оболочек={expected_bodies}, получено={bodies}")

    # Габариты
    pts = tris.reshape(-1, 3)
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    extents = bmax - bmin

    if abs(bmin[2]) > BED_EPS_MM:
        raise ValueError(f"{path.name}: основание вне Z=0 ({bmin[2]} мм)")
    fits_fbg6 = bool(np.all(extents <= np.asarray(FBG6_SAFE_BOX_MM) + BED_EPS_MM))
    profiles = {}
    for brim in BRIMS_MM:
        xy = extents[:2] / SHRINKAGE_XY + 2 * (brim + BRIM_GAP_MM)
        remaining = FBG6_SAFE_BOX_MM[:2] - xy
        profiles[brim] = {
            "xy_mm": tuple(map(float, xy)),
            "remaining_xy_mm": tuple(map(float, remaining)),
            "fits": bool(np.all(remaining >= -BED_EPS_MM) and extents[2] <= FBG6_SAFE_BOX_MM[2] + BED_EPS_MM),
        }

    # Отдельная проверка ориентации полок стапеля.
    if path.name == "gt33_bench_test_stand.stl":
        on_z18 = np.all(np.abs(tris[:, :, 2] - 18.0) < 1e-3, axis=1)
        inverted_z18 = int(np.sum(on_z18 & (tri_normals[:, 2] < -0.5)))
        if inverted_z18 > 0:
            raise AssertionError(f"{path.name}: найдено {inverted_z18} перевёрнутых граней на Z=18.0!")

    # Перекрёстная проверка через trimesh (если доступен)
    tm_watertight = None
    tm_winding = None
    if find_spec("trimesh") is not None:
        import trimesh
        tm = trimesh.load_mesh(str(path), force="mesh")
        tm_watertight = bool(tm.is_watertight)
        tm_winding = bool(tm.is_winding_consistent)
        tm_bodies = len(tm.split(only_watertight=False))
        if not (tm_watertight and tm_winding):
            raise AssertionError(
                f"{path.name}: trimesh validation failed (watertight={tm_watertight}, winding={tm_winding})"
            )
        if tm_bodies != bodies:
            raise ValueError(f"{path.name}: trimesh насчитал {tm_bodies} оболочек вместо {bodies}")

    return {
        "file": path.name,
        "triangles": n_tris,
        "size_kb": round(len(raw) / 1024.0, 1),
        "extents_mm": tuple(round(float(x), 2) for x in extents),
        "z_min_mm": round(float(bmin[2]), 3),
        "volume_cm3": round(signed_vol / 1000.0, 2),
        "est_pla_g_solid": round((signed_vol / 1000.0) * 1.24, 1),
        "watertight": True,
        "trimesh_watertight": tm_watertight,
        "trimesh_winding": tm_winding,
        "bodies": bodies,
        "fits_fbg6": fits_fbg6,
        "brim_profiles": profiles,
    }


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    default_dir = script_dir if script_dir.name == "stl" else script_dir.parent / "stl" / "calibration"
    parser = argparse.ArgumentParser(description="Стартовые STL прототипа GT3.3 PRO.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_dir,
        help=f"Каталог для STL (по умолчанию: {default_dir})",
    )
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("gt33_nose_bushing_15to12.stl", make_nose_bushing_nominal(), "GT3.3 Nose Bushing 15to12mm Nominal", 1),
        ("gt33_nose_bushing_15to12_fit_kit.stl", make_nose_bushing_fit_kit(), "GT3.3 Nose Bushing 15to12mm 4-Fit Kit", 4),
        ("gt33_hopup_spacer_kit.stl", make_hopup_spacer_kit(), "GT3.3 HopUp Spacer Kit 0.5-2.0mm", 4),
        ("gt33_optical_selector_plate_white.stl", make_optical_selector_plate_white(), "GT3.3 Optical Selector Plate V2 T238", 1),
        ("gt33_bench_test_stand.stl", make_bench_test_stand(), "GT3.3 Dual-Mode Bench Test Stand BCM MOD3", 1),
    ]

    print(f"Стартовые STL: {out_dir}")
    print(f"ASSUMED: окно {FBG6_SAFE_BOX_MM} мм, XY / {SHRINKAGE_XY}, зазор брима {BRIM_GAP_MM} мм.")
    print("Оценка на отдельном столе по полной проекции при 0°, без поддержек и дополнительных контуров.")
    fit_all = True
    print("-" * 105)
    for filename, mesh, header, exp_bodies in targets:
        stl_path = out_dir / filename
        write_binary_stl(stl_path, mesh, header)
        info = validate_stl(stl_path, expected_bodies=exp_bodies)
        ex, ey, ez = info["extents_mm"]
        fit_all &= info["fits_fbg6"]
        print(
            f"CALCULATED: {info['file']} | граней={info['triangles']} | "
            f"{ex:.2f} × {ey:.2f} × {ez:.2f} мм | объём={info['volume_cm3']:.2f} см³ | "
            f"оболочек={info['bodies']} | STL: {'в окне' if info['fits_fbg6'] else 'вне окна'} | "
            f"trimesh: {'не установлен' if info['trimesh_watertight'] is None else 'замкнуто, обход согласован'}"
        )
        for brim, profile in info["brim_profiles"].items():
            x, y = profile["xy_mm"]
            print(f"  Брим {brim} мм: {x:.2f} × {y:.2f} мм — {'в окне' if profile['fits'] else 'вне окна'}")
    print("-" * 105)
    print("UNVERIFIED: посадки, совместимость и траектории печати. Сверьте с деталями и слайсером.")
    return 0 if fit_all else 1


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
