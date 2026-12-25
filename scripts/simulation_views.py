"""One result set for the portable report, charts, offline player and film."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#edf3fa", "#a8bbce", "#263546"
CYAN, AMBER, CORAL, BLUE = "#54e3d3", "#ffbc65", "#ff7477", "#89afff"


def chart(data, out):
    ball, kin = data["ballistics"], data["kinematics_3d"]
    struct, gb = data["structural_mechanics"], data["gearbox_strength"]
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), facecolor="#0a111c")
    fig.subplots_adjust(left=0.077, right=0.95, top=0.856, bottom=0.08, wspace=0.26, hspace=0.53)
    fig.text(0.055, 0.936, "PAAR15  /  GT3.3", fontsize=28, color=INK, weight="bold")
    fig.text(
        0.056,
        0.905,
        f"REV 02.1    /    ПРОТОТИП     •     СИМУЛЯЦИЯ     /     {len(ball['replay'])} СЦЕНАРИЕВ     /     НЕ ИСПЫТАНИЯ",
        color=MUTED,
        size=11,
    )
    fig.text(0.95, 0.94, data["assessment"]["status"], fontsize=22, weight="bold", ha="right", color=AMBER)
    fig.text(
        0.95,
        0.905,
        f"STL   {kin['mesh_status']}      /      CAD   {kin['cad_status']}      /      SHA-256   {kin['assembly_match']}",
        ha="right",
        color=MUTED,
        size=10,
    )
    titles = [
        "01   Давление в цилиндре  /  бар, абс.",
        "02   Скорость шара  /  м/с",
        "03   PDW  /  хронограф и модель, м/с",
        "04   Запас времени  /  мс, две гипотезы",
        "05   Приклад  /  коэффициент запаса",
        "06   Сечение LDX  /  оценка по Гудману",
    ]
    for ax, title in zip(axes.flat, titles):
        ax.set_facecolor("#101c2a")
        ax.set_title(title, fontsize=14, loc="left", color=INK, weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=8)
        ax.xaxis.label.set_color(MUTED)
    for ax, col in zip(axes[0], (2, 4)):
        for name, color, label in [
            ("M4_363_M118_028_Type0", CYAN, "363 / Type 0"),
            ("DMR_430_M140_036_Stock", CORAL, "430 / порт"),
            ("DMR_430_M140_036_Type0", AMBER, "430 / Type 0"),
        ]:
            points = np.asarray(ball["animation_traces"][name])
            ax.plot(points[:, 0], points[:, col], color=color, lw=2.2, label=label)
            ax.scatter(*points[-1, [0, col]], color=color, s=22)
        ax.set_xlabel("Время от начала цикла модели, мс", labelpad=6)
        ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    ax, timing = axes[1]
    for i, row in enumerate(ball["pdw_comparison"]):
        v = row["measured_ms"]
        ax.vlines(i, min(v), max(v), color=CYAN, lw=2)
        ax.scatter([i] * len(v), v, color=CYAN, s=30, label="E9800-X" if not i else None)
        ax.scatter(i, row["model_ms"], color=AMBER, s=48, marker="x", label="Модель" if not i else None)
    ax.set_xticks(range(len(ball["pdw_comparison"])), [f"{i+1:02}" for i in range(len(ball["pdw_comparison"]))])
    ax.set_xlabel("Серии из таблицы PDW в отчёте", labelpad=6)
    ax.legend(frameon=False, labelcolor=INK, ncol=2, loc="lower left")
    for i, (name, run) in enumerate(ball["timing"].items()):
        for c, color in zip(run["cases"], (CYAN, CORAL)):
            v = c["margin_ms"]
            timing.barh(i, v, color=color, height=0.42, label=c["source"] if not i else None)
            timing.text(v / 2, i, f"{v:+.2f}", color="#07101c", weight="bold", ha="center", va="center")
    timing.set_yticks(range(3), ["Stock", "M130", "M140"])
    timing.axvline(0, color=INK, lw=1)
    timing.set_xlabel("Слева — архивный отчёт, справа — исходный скрипт", labelpad=6)
    body, fatigue = axes[2]
    loads = struct["load_cases"]
    if not loads:
        body.text(0.5, 0.5, "SKIP   /   Нет проверенных сечений крепления",
                  color=AMBER, transform=body.transAxes, ha="center")
    else:
        for label, key, color in [
            ("Смятие щёк", "abs_bearing_cheeks_SF", AMBER),
            ("Смятие шипа", "abs_bearing_tenon_SF", CORAL),
            ("Изгиб хвостовика", "stub_bending_SF_Z", CYAN),
            ("Изгиб трубы", "tube_bending_SF_Z", BLUE),
        ]:
            body.plot([r["load_N"] for r in loads], [r[key] for r in loads], "o-", color=color, label=label, lw=2)
    body.set_xticks([r["load_N"] for r in loads])
    body.set_xlabel("Статический эквивалент нагрузки, Н", labelpad=6)
    body.set_ylim(bottom=0)
    if gb["spring_cases"]:
        for mode, material, label, color in [
            ("live_032g", "7075", "7075 · шар", CYAN),
            ("dry_fire", "7075", "7075 · без шара", BLUE),
            ("dry_fire", "ZnAl", "ZnAl · без шара", AMBER),
        ]:
            vals = [
                r["modes"][mode]["pads"]["POM_LDX_2mm"]["SF_fatigue_1e7_" + material] for r in gb["spring_cases"]
            ]
            fatigue.plot(
                [r["spring"].split("_")[0] for r in gb["spring_cases"]], vals, "o-", color=color, label=label, lw=2
            )
        fatigue.set_xlabel("Условный цикл, не прогноз ресурса", labelpad=6)
        fatigue.set_ylim(bottom=0)
    else:
        fatigue.text(
            0.5,
            0.5,
            "SKIP   /   Нет проверенного сечения GLB",
            color=AMBER,
            transform=fatigue.transAxes,
            ha="center",
        )
    for ax in axes[2]:
        if ax.lines:
            ax.axhspan(0, 1, color=CORAL, alpha=0.10)
            ax.axhline(1, color=CORAL, ls="--", lw=1)
            ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    fig.text(
        0.055,
        0.018,
        "GT3.3   /   Расчётные сценарии. Хронограф относится только к Arcturus PDW.    •    Контакт задника и подача не подтверждены.",
        color=MUTED,
        size=10,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def report(data, out, path):
    kin = data["kinematics_3d"]
    a, ball = data["assessment"], data["ballistics"]
    body, gb = data["structural_mechanics"], data["gearbox_strength"]
    low_loads = ", ".join(f"{v:g} Н" for v in a["body_below_unity_N"])
    public = HERE.name == "scripts"
    try:
        base = Path(os.path.relpath(out, path.parent)).as_posix()
    except ValueError:  # output and report on different Windows volumes
        base = out.as_uri()
    lines = [
        f"# PAAR15 × GT3.3 PRO · Rev 2.1 — {a['status']}",
        "",
        "> **Прототип · UNVERIFIED.** Нет испытаний собранного GT3.3. Расчёт не гарантирует работу, безопасность, ресурс или соответствие лимитам площадки.",
        "",
        f"[Интерактивная симуляция]({base}/simulation_replay.html) · [Исходные значения и траектории]({base}/simulation_results.json) · [Графики]({base}/simulation_charts.png)",
        "",
        "Скачайте HTML и откройте локально: данные уже внутри. Статус **REVIEW** означает, что вычисления завершены, но есть вопросы к конструкции и допущениям.",
        "",
        f"![Сводка расчётов]({base}/simulation_charts.png)",
        "",
        "## 1. Что проверено",
        "",
        f"- **STL: {kin['mesh_status']}** · **CAD: {kin['cad_status']}** · соответствие STL манифесту GLB: **{kin['assembly_match']}**.",
        f"- Расчётных сценариев 1D: **{len(ball['replay'])}**. Отрицательный запас времени: **{a['negative_margin_cases']}** случаев.",
        f"- Нагрузки с расчётным коэффициентом запаса ниже единицы: **{(low_loads or 'нет') if body['load_cases'] else 'SKIP'}**. Контакт задника не моделируется.",
        "- **MEASURED** — показания другого привода PDW и отдельные размеры GT3.3. **ASSUMED** — допущения. **CALCULATED** — численные результаты. **UNVERIFIED** — нужны физические испытания.",
        "",
    ]

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
        lines.append("")

    if "reason" in kin:
        lines.extend([f"Диагностика: `{kin['reason']}`", ""])
    table(
        ["STL", "Размеры, мм", "см³", "Замкнут / обход", "Вырождено", "Z min", "Результат"],
        (
            (
                r["file"],
                " × ".join(map(str, r.get("extents_mm", []))),
                r.get("volume_cm3", "—"),
                f"{r.get('watertight', '—')} / {r.get('winding', '—')}",
                r.get("degen_faces", "—"),
                r.get("zmin_mm", "—"),
                "PASS" if r["pass"] else "FAIL: " + r["error"],
            )
            for r in kin["stl_audit"]
        ),
    )
    if kin["available"]:
        rest = kin["mag_stroke_frames"][0]
        lines.extend(
            [
                f"**Эталонная сборка** · SHA-256 `{kin['glb_sha256']}`. Манифест проверяет, что STL относятся к этому экспорту, а не физическую посадку.",
                "",
                f"**{kin['collision_zero_count']}** выбранных пар в пределах порога {kin['tolerance_mm3']:g} мм³. Это не все сочетания и не минимальные зазоры. В JSON пересечения в пределах порога записаны как 0.",
                "",
                f"**Стык половин и защёлка в покое входят в матрицу.** Минимум между сетками защёлки и магазина: {kin['mag_seated_clearance_mm']} мм. При попытке сдвинуть магазин без нажатия на 1 и 5 мм вниз объём помехи: {rest['mag_stop_1mm_mm3']:.3f} и {rest['mag_upper_wall_vol_mm3']:.3f} мм³. Это тест геометрического упора, не деформация и не сила удержания.",
                "",
                "Хоп — габаритная модель. Нулевая несоосность, контакт втулки, удержание и свободное выпадение магазина не подтверждены. Эталон LDX не совпадает с GT3.3: высота переднего блока 36,86 мм в CAD против 38,9 мм на фото №16.",
                "",
            ]
        )
        table(
            ["Проверка", "В пределах критерия / выборка"],
            (
                (label, f"{sum(r[key] for r in rows)}/{len(rows)}" if rows else "SKIP")
                for label, rows, key in [
                    ("Ход кнопки, шаг 0,25 мм", kin["mag_stroke_frames"], "pass"),
                    ("Траектория магазина, шаг 5 мм, включая хоп", kin["mag_trajectory_frames"], "drop_free_pass"),
                    ("Калибр QSC за задней плоскостью", kin["qsc_sweep_frames"], "pass"),
                ]
            ),
        )
        lines.extend(
            [
                f"Первый ход кнопки без помехи при смещении магазина на 1 мм / на обеих отметках: **{kin['mag_release_unlock_stroke_mm']} / {kin['mag_release_dropfree_stroke_mm']} мм**. `None` — не достигнуто. Критерий: освобождение не позднее 2,5 мм. Проверка QSC ограничена прямым калибром Ø18,5 в диапазоне Y=193,8…360 мм; поворот и извлечение из зацепления не проверяются.",
                "",
                "<details><summary>Пары и результаты прохода калибра</summary>",
                "",
            ]
        )
        table(
            ["Пара", "Объём, мм³", "Статус"],
            (
                (r["part_a"] + " × " + r["part_b"], f"{r['volume_mm3']:.6f}", "PASS" if r["pass"] else "FAIL")
                for r in kin["collision_matrix"]
            ),
        )
        table(["Калибр × деталь", "Объём, мм³"], kin["qsc_full_tunnel_mm3"].items())
        lines.extend(["</details>", ""])

    lines.extend(
        [
            "## 2. PDW · MEASURED против CALCULATED",
            "",
            "E9800-X, Arcturus AT-AR03 PDW, ~200 мм. Источник: `FUCKPDW/README.md`, §3, в том числе фото `06_хрон_лог_97.6_97.6_98.2.jpg` за 24 декабря. Это сводные значения и границы диапазонов для разных конфигураций, не независимая выборка GT3.3. В журнале 04.12 отмечены и выбросы 77,4–110,1 м/с без однозначной привязки к массе шара; они не включены в расчёт отклонений.",
            "",
            "Для сопоставимости во всех расчётах PDW принят эффективный ход сжатия 20 мм. Загрязнение, фактическое состояние уплотнений и изменение комплектующих по датам модель не воспроизводит. Δ = (модель / наблюдение − 1) × 100%.",
            "",
        ]
    )
    table(
        ["№", "Этап", "Пружина", "г", "Хрон, м/с", "Модель, м/с", "Δ, %"],
        (
            (
                i,
                r["stage"],
                r["spring"],
                r["bb_g"],
                " / ".join(map(str, r["measured_ms"])),
                r["model_ms"],
                " / ".join(f"{v:+.1f}" for v in r["differences_pct"]),
            )
            for i, r in enumerate(ball["pdw_comparison"], 1)
        ),
    )
    lines.extend(
        [
            "## 3. GT3.3 · расчётные сценарии",
            "",
            "Полунеявный Эйлер, шаг 1 мкс. Связанные движение поршня и шара, политропа n=1,25, потери в канале и утечка через кольцевой зазор. Начальная посадка 5 мм вычитается из длины хода шара. `t_impact_ms: null` означает, что до выхода шара удара не было. Строки анимации прорежены до шага 20 мкс, последняя точка — выход.",
            "",
            "Жёсткости получены обратным расчётом по номинальным энергиям при 0,20 г, 363 мм, Type 0. Это калибровка по маркировке, не испытание пружин. Масса для движения включает долю пружины (25 г); в энергии удара учитывается только узел поршня (22 г).",
            "",
        ]
    )
    table(
        ["Маркировка", "k, Н/м", "Взведённая, Н"],
        ((s, v["k_Nm"], v["F_cocked_N"]) for s, v in ball["springs"].items()),
    )
    lines.extend(
        [
            "Матрица: энергия в Дж / скорость в м/с. **↑** — выше верхней границы сценария (1,70 либо 2,20 Дж), сравнение до округления. Ни одна строка не означает допуск на игру. Проверяют на хронографе с фактическим шаром и по правилам конкретной площадки.",
            "",
        ]
    )
    for scene, springs in ball["matrix"].items():
        masses = list(next(iter(next(iter(springs.values())).values())))
        lines.extend([f"### {scene}", ""])
        table(
            ["Пружина", "Цилиндр", "CVR", *masses],
            (
                (
                    spring,
                    cyl,
                    rows[masses[0]]["cvr"],
                    *(
                        f"{r['energy_J']:.4f} / {r['velocity_ms']:.2f}"
                        + (" **↑**" if r["above_scenario_ceiling"] else "")
                        for r in rows.values()
                    ),
                )
                for spring, cyls in springs.items()
                for cyl, rows in cyls.items()
            ),
        )
    lines.extend(
        [
            "### Чувствительность к шагу",
            "",
            "Повтор с теми же пружинами и вдвое меньшим шагом. Малое расхождение численных решений не доказывает физическую точность.",
            "",
        ]
    )
    table(
        ["Длина, мм", "Сжатие, мм", "г", "1 мкс, м/с", "0,5 мкс, м/с", "Δ, м/с"],
        (
            (r["barrel_mm"], r["compression_mm"], r["bb_g"], r["v_1us_ms"], r["v_half_us_ms"], r["delta_v_ms"])
            for r in ball["step_sensitivity"]
        ),
    )
    lines.extend(
        [
            "## 4. Тайминг · ASSUMED",
            "",
            "Старая реализация и архивное описание используют разные параметры. Здесь показаны оба набора: `t = √(2sm/F)`, запас = окно − t. Постоянная сила, угол 25° и линейная зависимость оборотов от нагрузки — допущения. 16,4 RPS взяты из PDW. Расхождение знаков исключает вывод о гарантированном закрытии.",
            "",
        ]
    )
    table(
        ["Пружина", "RPS", "Окно, мс", "Источник", "мм / г / Н", "Возврат, мс", "Запас, мс"],
        (
            (
                s,
                v["est_rps_11v"],
                v["window_ms"],
                c["source"],
                f"{c['stroke_mm']} / {c['moving_mass_g']} / {c['force_N']}",
                c["return_ms"],
                f"{c['margin_ms']:+.3f}",
            )
            for s, v in ball["timing"].items()
            for c in v["cases"]
        ),
    )
    lines.extend(
        [
            "## 5. Условные нагрузки · CALCULATED, не МКЭ",
            "",
            "Статический эквивалент, не падение. Допущения для сплошного ABS: изгиб 38 МПа в плоскости и 20 МПа поперёк слоёв, смятие 35 МПа. Для каждого сечения берём меньший предел изгиба. Не учтены неполное заполнение, концентрация напряжений, ползучесть, изгиб болта и замыкание зазоров. SF > 1 не гарантирует прочности отпечатка.",
            "",
        ]
    )
    if body["load_cases"]:
        m = kin["mount"]
        lines.extend([
            f"Сечения XZ из GLB с отверстиями и каналами, шаг 0,25 мм, дополнительно по оси болта и у границ. Сила поперёк оси трубы в плоскости YZ при Y={m['load_y_mm']:.2f} мм. В зоне нахлёста каждый элемент проверен на полный момент `F × (Y нагрузки − Y сечения)`, без сложения их жёсткости. Указана худшая выборка по напряжению, не сплошной поиск минимума.",
            "",
        ])
        table(["Участок", "Y, мм", "Ix, мм⁴", "Wx, мм³"], (
            (label, m[k]["y_mm"], m[k]["Ix_mm4"], m[k]["Wx_mm3"])
            for k, label in [("stub", "Хвостовик до конца шипа"), ("collar", "Воротник"), ("tube", "Труба за уступом")]
        ))
        lines.extend([
            f"**Допущение о передаче усилия.** Плечо нагрузки {body['section_properties']['buttstock_lever_arm_mm']:.2f} мм. На M5 отнесена реакция пары `M / L`, где L = {m['overlap_mm']:.2f} мм — длина перекрытия шипа и воротника. Щёки {m['cheeks_mm'][0]:g} / {m['cheeks_mm'][1]:g} мм, ширина шипа {m['tenon_mm']:g} мм. При максимальной нагрузке для SF ≥ 1 по смятию нужно эффективное плечо не меньше **{body['load_cases'][-1]['required_couple_arm_mm']:.2f} мм**. Реальная длина контакта неизвестна: при меньшем плече или неравной нагрузке щёк запас может быть исчерпан.",
            "",
        ])
        table(
            ["Н", "Срез M5", "Щёки", "Шип", "Выкалывание", "Хвостовик", "Воротник", "Труба", "Мин. SF", "Определяет"],
            (
                (c["load_N"], c["bolt_double_shear_SF"], c["abs_bearing_cheeks_SF"], c["abs_bearing_tenon_SF"],
                 c["abs_tearout_SF"], c["stub_bending_SF_Z"], c["collar_bending_SF_Z"], c["tube_bending_SF_Z"],
                 f"{c['min_sf']:.3f}" + (" **< 1**" if c["below_unity"] else ""), c["governing_mode"])
                for c in body["load_cases"]
            ),
        )
    else:
        lines.extend(["**SKIP** · Нет проверенных сечений крепления. Пересоберите GLB вместе со STL.", ""])
    lines.extend(
        [
            f"Балочная модель при 20 Н: прирост жёсткости ×{body['section_properties']['upper_M6_stiffness_gain_x']} **при допущении** 60% совместной работы. Это не замер СТП.",
            "",
        ]
    )
    table(
        ["Длина, мм", "Прогиб ABS, мм", "С M6, мм", "Проекция угла на 50 м, мм (без / с M6)"],
        (
            (
                r["length_mm"],
                r["tip_deflection_ABS_only_mm"],
                r["tip_deflection_with_M6_mm"],
                f"{r['shift_at_50m_ABS_only_mm']} / {r['shift_at_50m_with_M6_mm']}",
            )
            for r in body["upper_rigidity"].values()
        ),
    )
    if gb["spring_cases"]:
        sec = gb["section_geometry"]
        lines.extend(
            [
                f"### Сечение LDX · верх / низ {sec['A_top_bridge_mm2']} / {sec['A_bot_bridge_mm2']} мм²",
                "",
                "Оценка по слою 0,4 мм при Y=49 мм. Мостики аппроксимированы прямоугольниками. Условная диаграмма Гудмана R=0 при 10⁷ циклов, коэффициенты концентрации 1,65 и 2,85, табличные свойства сплавов и жёсткость демпферов — гипотезы. **Не прогноз ресурса и не предельные пружины.** В таблице — модельный запас по усталости, не кратность срока службы.",
                "",
            ]
        )
        table(
            ["Сценарий", "Режим", "Удар, Дж", "SF 7075, POM", "SF 7075, SHS", "SF ZnAl, POM", "Байонет 7075, SF"],
            (
                (
                    r["spring"],
                    m,
                    c["impact_1d"]["ke_impact_J"],
                    c["pads"]["POM_LDX_2mm"]["SF_fatigue_1e7_7075"],
                    c["pads"]["SHS_Silent_35mm"]["SF_fatigue_1e7_7075"],
                    c["pads"]["POM_LDX_2mm"]["SF_fatigue_1e7_ZnAl"],
                    r["bayonet_QSC"]["SF_7075"],
                )
                for r in gb["spring_cases"]
                for m, c in r["modes"].items()
            ),
        )
    else:
        lines.extend(["**SKIP** · Нет проверенного сечения LDX. Подстановка справочных значений отключена.", ""])
    lines.extend(
        [
            "## 6. Воспроизведение",
            "",
            "Python 3.13, команды из " + ("корня репозитория." if public else "каталога `второй_привод_GT33`."),
            "",
            "```sh",
            "python -m pip install -r requirements.txt",
            "python scripts/generate_gt33_parts.py" if public else "python stl/generate_gt33_parts.py",
            "python scripts/build_paar15_gt33.py" if public else "python cad/build_paar15_gt33.py",
            (
                "python scripts/run_paar15_gt33_simulation.py --out-dir media --report docs/04_simulation_report.md"
                if public
                else "python simulation/run_paar15_gt33_simulation.py"
            ),
            "```",
            "",
            "Для сборки нужны `sources/paar15_v4/files/` (PAAR15 V4 EVO #5550605), `sources/ldx_gearbox/LDX.stp` (MeowCha) и `sources/atelier_m4/M4 Assemblage.step` (Atelier de JB). Публичная копия не включает чужие модели. Можно указать каталог `--sources-dir` при сборке или использовать согласованные `--glb` и `--stl-dir` при расчёте.",
            "",
            "Код выхода: `0` — расчёт завершён, требуется анализ; `1` — ошибка входа или критерия; `2` — неполная проверка (нет GLB или достоверного манифеста). Для прогона без CAD указывайте отдельный `--out-dir`, чтобы не заменить полную сводку. Явно заданный отсутствующий GLB — ошибка, а не автоматический поиск.",
            "",
        ]
    )
    if not public:
        lines.extend(
            [
                "### Трейлер",
                "",
                "После полного расчёта: `python trailer/compose_trailer.py`. Нужны Blender 5.3 (EEVEE, с `--blender` можно задать путь), локальный `trailer/soundtrack.wav` и кириллические шрифты Windows или DejaVu. Готовые планы v3 можно передать через `--plates КАТАЛОГ`. Механизмы на рендере — иллюстрации; временные графики и показания берутся из JSON.",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def publish(data, out, path):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (HERE / "replay.html").read_text(encoding="utf-8")
    (out / "simulation_replay.html").write_text(
        template.replace('"RESULT_DATA"', payload.replace("<", r"\u003c")), encoding="utf-8"
    )
    (out / "simulation_results.json").write_text(payload + "\n", encoding="utf-8")
    chart(data, out / "simulation_charts.png")
    report(data, out, path)
