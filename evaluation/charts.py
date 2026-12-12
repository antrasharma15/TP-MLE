"""Pure-Pillow PNG chart generation for TP-MLE evaluation (no extra installs needed)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from tp_mle.decay.temporal_decay import DEFAULT_DOMAIN_HALF_LIVES

if TYPE_CHECKING:
    from evaluation.metrics import AggregateMetrics, ScenarioEvaluationRecord


def _load_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean TrueType font if available on Windows, else Pillow default."""
    for candidate in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_grouped_bar_chart(
    *,
    output_path: Path,
    title: str,
    y_label: str,
    categories: list[str],
    series_a_name: str,
    series_a_vals: list[float],
    series_a_color: tuple[int, int, int],
    series_b_name: str,
    series_b_vals: list[float],
    series_b_color: tuple[int, int, int],
    y_max: float = 1.0,
) -> Path:
    width, height = 960, 560
    left, right, top, bottom = 90, 40, 85, 95
    plot_w = width - left - right
    plot_h = height - top - bottom

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(20)
    label_font = _load_font(13)
    small_font = _load_font(11)

    # Title
    draw.text((left, 20), title, fill=(15, 23, 42), font=title_font)

    # Legend
    draw.rectangle([left, 52, left + 16, 66], fill=series_a_color)
    draw.text((left + 22, 51), series_a_name, fill=(30, 41, 59), font=label_font)
    draw.rectangle([left + 220, 52, left + 236, 66], fill=series_b_color)
    draw.text((left + 242, 51), series_b_name, fill=(30, 41, 59), font=label_font)

    # Grid & Y-axis ticks
    ticks = 5
    for idx in range(ticks + 1):
        val = (y_max / ticks) * idx
        y = top + plot_h - int((val / y_max) * plot_h)
        draw.line([(left, y), (left + plot_w, y)], fill=(226, 232, 240), width=1)
        draw.text((22, y - 8), f"{val:.2f}", fill=(71, 85, 105), font=small_font)

    # Axes
    draw.line([(left, top), (left, top + plot_h)], fill=(71, 85, 105), width=2)
    draw.line(
        [(left, top + plot_h), (left + plot_w, top + plot_h)],
        fill=(71, 85, 105),
        width=2,
    )
    draw.text((12, top - 24), y_label, fill=(51, 65, 85), font=small_font)

    # Grouped bars
    n = max(1, len(categories))
    group_w = plot_w / n
    bar_w = min(46, int(group_w * 0.30))
    gap = 8

    for idx, cat in enumerate(categories):
        cx = int(left + (idx + 0.5) * group_w)
        a_val = max(0.0, min(y_max, series_a_vals[idx]))
        b_val = max(0.0, min(y_max, series_b_vals[idx]))

        a_h = int((a_val / y_max) * plot_h)
        b_h = int((b_val / y_max) * plot_h)

        ax0, ay0, ax1, ay1 = cx - gap // 2 - bar_w, top + plot_h - a_h, cx - gap // 2, top + plot_h
        bx0, by0, bx1, by1 = cx + gap // 2, top + plot_h - b_h, cx + gap // 2 + bar_w, top + plot_h

        draw.rectangle([ax0, ay0, ax1, ay1], fill=series_a_color)
        draw.rectangle([bx0, by0, bx1, by1], fill=series_b_color)

        draw.text((ax0 + 2, max(top, ay0 - 16)), f"{a_val:.2f}", fill=(51, 65, 85), font=small_font)
        draw.text((bx0 + 2, max(top, by0 - 16)), f"{b_val:.2f}", fill=(30, 58, 138), font=small_font)

        for line_idx, line in enumerate(cat.split("\n")):
            draw.text(
                (cx - len(line) * 3, top + plot_h + 12 + line_idx * 16),
                line,
                fill=(30, 41, 59),
                font=label_font,
            )

    img.save(output_path, format="PNG")
    return output_path


def _draw_decay_curves_chart(output_path: Path) -> Path:
    width, height = 960, 560
    left, right, top, bottom = 90, 40, 85, 80
    plot_w = width - left - right
    plot_h = height - top - bottom

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(20)
    label_font = _load_font(12)
    small_font = _load_font(11)

    draw.text(
        (left, 20),
        "TP-MLE Domain Temporal Decay vs. Constant Stored C0",
        fill=(15, 23, 42),
        font=title_font,
    )

    for idx in range(6):
        val = 0.2 * idx
        y = top + plot_h - int(val * plot_h)
        draw.line([(left, y), (left + plot_w, y)], fill=(226, 232, 240), width=1)
        draw.text((25, y - 8), f"{val:.1f}", fill=(71, 85, 105), font=small_font)

    max_days = 200
    for d in (0, 50, 100, 150, 200):
        x = left + int((d / max_days) * plot_w)
        draw.line([(x, top), (x, top + plot_h)], fill=(241, 245, 249), width=1)
        draw.text((x - 10, top + plot_h + 10), f"{d}d", fill=(71, 85, 105), font=small_font)

    draw.line([(left, top), (left, top + plot_h)], fill=(71, 85, 105), width=2)
    draw.line(
        [(left, top + plot_h), (left + plot_w, top + plot_h)],
        fill=(71, 85, 105),
        width=2,
    )

    # Constant stored C0 = 0.90 reference line
    y_c0 = top + plot_h - int(0.90 * plot_h)
    draw.line([(left, y_c0), (left + plot_w, y_c0)], fill=(100, 116, 139), width=2)
    draw.text((left + 10, y_c0 - 16), "Stored C0 = 0.90 (unmodified)", fill=(71, 85, 105), font=small_font)

    # Doubt threshold = 0.50 (risk=0.50, cost=0.25)
    y_doubt = top + plot_h - int(0.50 * plot_h)
    draw.line([(left, y_doubt), (left + plot_w, y_doubt)], fill=(220, 38, 38), width=2)
    draw.text((left + 10, y_doubt - 16), "Doubt threshold (0.50)", fill=(185, 28, 28), font=small_font)

    palette = [
        (239, 68, 68),
        (249, 115, 22),
        (37, 99, 235),
        (16, 185, 129),
        (139, 92, 246),
    ]
    legend_y = 54
    legend_x = left
    color_idx = 0
    for cat_name, half_life in DEFAULT_DOMAIN_HALF_LIVES.items():
        if cat_name == "general":
            continue
        color = palette[color_idx % len(palette)]
        color_idx += 1
        lam = math.log(2.0) / half_life
        pts: list[tuple[int, int]] = []
        for d in range(0, max_days + 1, 4):
            val = 0.90 * math.exp(-lam * d)
            px = left + int((d / max_days) * plot_w)
            py = top + plot_h - int(val * plot_h)
            pts.append((px, py))
        draw.line(pts, fill=color, width=3)

        draw.rectangle([legend_x, legend_y, legend_x + 12, legend_y + 12], fill=color)
        txt = f"{cat_name} ({int(half_life)}d)"
        draw.text((legend_x + 16, legend_y - 1), txt, fill=(30, 41, 59), font=small_font)
        legend_x += 170

    draw.text((left + plot_w // 2 - 80, height - 30), "Elapsed Days Since Verification", fill=(30, 41, 59), font=label_font)
    img.save(output_path, format="PNG")
    return output_path


def _draw_token_composition_chart(
    *,
    output_path: Path,
    base_records: list[ScenarioEvaluationRecord],
    tp_records: list[ScenarioEvaluationRecord],
) -> Path:
    width, height = 760, 520
    left, right, top, bottom = 90, 40, 85, 85
    plot_w = width - left - right
    plot_h = height - top - bottom

    base_useful = sum(r.useful_tokens for r in base_records) / len(base_records)
    base_other = sum(r.wasted_tokens for r in base_records) / len(base_records)
    tp_useful = sum(r.useful_tokens for r in tp_records) / len(tp_records)
    tp_other = sum(r.wasted_tokens for r in tp_records) / len(tp_records)

    max_tot = max(10.0, base_useful + base_other, tp_useful + tp_other)
    y_max = math.ceil(max_tot / 20.0) * 20.0

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(20)
    label_font = _load_font(13)
    small_font = _load_font(11)

    draw.text((left, 20), "Mean Prompt Token Composition per Query", fill=(15, 23, 42), font=title_font)
    draw.rectangle([left, 52, left + 16, 66], fill=(37, 99, 235))
    draw.text((left + 22, 51), "Useful Expected Fact Tokens", fill=(30, 41, 59), font=label_font)
    draw.rectangle([left + 240, 52, left + 256, 66], fill=(203, 213, 225))
    draw.text((left + 262, 51), "Framing / Unverified / Stale / Leaked Tokens", fill=(30, 41, 59), font=label_font)

    for idx in range(6):
        val = (y_max / 5) * idx
        y = top + plot_h - int((val / y_max) * plot_h)
        draw.line([(left, y), (left + plot_w, y)], fill=(226, 232, 240), width=1)
        draw.text((25, y - 8), f"{val:.0f}", fill=(71, 85, 105), font=small_font)

    draw.line([(left, top), (left, top + plot_h)], fill=(71, 85, 105), width=2)
    draw.line([(left, top + plot_h), (left + plot_w, top + plot_h)], fill=(71, 85, 105), width=2)

    bars = [
        ("Conventional Baseline", base_useful, base_other),
        ("TP-MLE", tp_useful, tp_other),
    ]
    bar_w = 110
    for idx, (name, useful, other) in enumerate(bars):
        cx = int(left + (idx + 0.5) * (plot_w / 2))
        uh = int((useful / y_max) * plot_h)
        oh = int((other / y_max) * plot_h)
        x0, x1 = cx - bar_w // 2, cx + bar_w // 2
        y_base = top + plot_h
        draw.rectangle([x0, y_base - uh, x1, y_base], fill=(37, 99, 235))
        draw.rectangle([x0, y_base - uh - oh, x1, y_base - uh], fill=(203, 213, 225))
        draw.text(
            (x0 + 8, max(top, y_base - uh - oh - 18)),
            f"total={useful + other:.1f} ({useful:.1f} useful)",
            fill=(30, 41, 59),
            font=small_font,
        )
        draw.text((cx - len(name) * 3, y_base + 14), name, fill=(30, 41, 59), font=label_font)

    img.save(output_path, format="PNG")
    return output_path


def generate_all_charts(
    *,
    charts_dir: Path,
    overall_base: AggregateMetrics,
    overall_tp: AggregateMetrics,
    cat_base: dict[str, AggregateMetrics],
    cat_tp: dict[str, AggregateMetrics],
    base_records: list[ScenarioEvaluationRecord],
    tp_records: list[ScenarioEvaluationRecord],
) -> list[Path]:
    """Generate all 4 PNG charts into charts_dir using Pillow."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    p1 = _draw_grouped_bar_chart(
        output_path=charts_dir / "overall_comparison.png",
        title="TP-MLE vs. Conventional Baseline (Overall Synthetic Benchmark)",
        y_label="Score / Rate",
        categories=["SMER\n(Scen. ↓)", "TLR\n(Scen. ↓)", "Strict FCS\n(↑)", "Fact Recall\n(↑)", "TCE Ratio\n(↑)"],
        series_a_name="Conventional Baseline",
        series_a_vals=[
            overall_base.smer_scenario,
            overall_base.tlr_scenario,
            overall_base.strict_fcs,
            overall_base.mean_expected_fact_recall,
            overall_base.tce_useful_token_ratio,
        ],
        series_a_color=(148, 163, 184),
        series_b_name="TP-MLE",
        series_b_vals=[
            overall_tp.smer_scenario,
            overall_tp.tlr_scenario,
            overall_tp.strict_fcs,
            overall_tp.mean_expected_fact_recall,
            overall_tp.tce_useful_token_ratio,
        ],
        series_b_color=(37, 99, 235),
        y_max=1.0,
    )

    cats = sorted(cat_tp.keys())
    p2 = _draw_grouped_bar_chart(
        output_path=charts_dir / "category_breakdown.png",
        title="Strict Factual Consistency (FCS) by Scenario Category",
        y_label="Strict FCS (↑)",
        categories=[c.replace("_", "\n") for c in cats],
        series_a_name="Conventional Baseline",
        series_a_vals=[cat_base[c].strict_fcs for c in cats],
        series_a_color=(148, 163, 184),
        series_b_name="TP-MLE",
        series_b_vals=[cat_tp[c].strict_fcs for c in cats],
        series_b_color=(22, 163, 74),
        y_max=1.0,
    )

    p3 = _draw_decay_curves_chart(charts_dir / "temporal_decay_curves.png")
    p4 = _draw_token_composition_chart(
        output_path=charts_dir / "token_composition.png",
        base_records=base_records,
        tp_records=tp_records,
    )
    return [p1, p2, p3, p4]
