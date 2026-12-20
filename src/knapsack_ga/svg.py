"""Small dependency-free SVG chart helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


VARIANT_LABELS = {
    "baseline": "Базовый",
    "uniform": "Равном.",
    "roulette": "По весам",
    "greedy_seeded": "Жадный старт",
    "penalty": "Штраф",
    "adaptive_mutation": "Адаптация",
    "greedy_uniform": "Ж+Р",
    "uniform_penalty": "Р+Ш",
    "greedy_penalty": "Ж+Ш",
    "greedy_uniform_penalty": "Ж+Р+Ш",
}


def write_bar_chart(
    path: Path,
    *,
    title: str,
    y_label: str,
    values: list[tuple[str, float]],
) -> None:
    width, height = 1000, 560
    left, right, top, bottom = 90, 35, 75, 110
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum = max((value for _, value in values), default=1.0)
    maximum = max(maximum, 1.0)
    bar_slot = plot_width / max(1, len(values))
    bar_width = bar_slot * 0.62
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="38" text-anchor="middle" font-size="24" font-family="Arial">{escape(title)}</text>',
    ]
    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height - plot_height * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-size="13" fill="#374151">{value:.1f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" stroke="#111827"/>')
    for index, (label, value) in enumerate(values):
        x = left + index * bar_slot + (bar_slot - bar_width) / 2
        bar_height = plot_height * max(0.0, value) / maximum
        y = top + plot_height - bar_height
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#527da8"/>')
        parts.append(f'<text x="{x+bar_width/2:.1f}" y="{y-8:.1f}" text-anchor="middle" font-size="12" fill="#111827">{value:.2f}</text>')
        parts.append(f'<text x="{x+bar_width/2:.1f}" y="{top+plot_height+24}" text-anchor="middle" font-size="12" fill="#111827">{escape(label)}</text>')
    parts.append(f'<text x="24" y="{top+plot_height/2}" transform="rotate(-90 24 {top+plot_height/2})" text-anchor="middle" font-size="15" font-family="Arial">{escape(y_label)}</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_line_chart(
    path: Path,
    *,
    title: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, list[tuple[float, float]]]],
) -> None:
    width, height = 1000, 560
    left, right, top, bottom = 90, 45, 75, 100
    plot_width = width - left - right
    plot_height = height - top - bottom
    points = [point for _, values in series for point in values]
    max_x = max((x for x, _ in points), default=1.0) or 1.0
    max_y = max((y for _, y in points), default=1.0) or 1.0
    max_y = max(1.0, max_y)
    palette = ["#2f6f9f", "#c26a35", "#3b8c63", "#8a5ba8"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="38" text-anchor="middle" font-size="24" font-family="Arial">{escape(title)}</text>',
    ]
    for tick in range(6):
        y_value = max_y * tick / 5
        y = top + plot_height - plot_height * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-size="13" fill="#374151">{y_value:.1f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}" stroke="#111827"/>')
    parts.append(f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" stroke="#111827"/>')
    for tick in range(6):
        x_value = max_x * tick / 5
        x = left + plot_width * tick / 5
        parts.append(f'<line x1="{x:.1f}" y1="{top+plot_height}" x2="{x:.1f}" y2="{top+plot_height+5}" stroke="#111827"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_height+20}" text-anchor="middle" font-size="12">{x_value:.0f}</text>')
    for index, (label, values) in enumerate(series):
        color = palette[index % len(palette)]
        coordinates = []
        for x_value, y_value in values:
            x = left + plot_width * x_value / max_x
            y = top + plot_height - plot_height * y_value / max_y
            coordinates.append(f"{x:.1f},{y:.1f}")
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
        if coordinates:
            parts.append(f'<polyline points="{" ".join(coordinates)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        legend_x = left + index * 190
        parts.append(f'<line x1="{legend_x}" y1="{height-28}" x2="{legend_x+24}" y2="{height-28}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+31}" y="{height-23}" font-size="13" fill="#111827">{escape(label)}</text>')
    parts.append(f'<text x="{width/2}" y="{height-53}" text-anchor="middle" font-size="15" font-family="Arial">{escape(x_label)}</text>')
    parts.append(f'<text x="24" y="{top+plot_height/2}" transform="rotate(-90 24 {top+plot_height/2})" text-anchor="middle" font-size="15" font-family="Arial">{escape(y_label)}</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
