"""Small SVG charts without dependencies: line panels over load, and grouped bars.

Colours: the first three slots of a palette checked for colour-blind safety
(blue, orange, aqua) for the three speculation methods, and a neutral grey for
the baseline. Every marker carries a tooltip with its exact value, every line a
direct label, and every chart has a table next to it in tables.md.
"""

import math
from html import escape
from typing import Any

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = {"none": "#898781", "ngram": "#2a78d6", "draft_model": "#eb6834", "eagle3": "#1baf7a"}
FONT = "font-family='system-ui, -apple-system, Segoe UI, sans-serif'"


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick values that cover low..high."""
    if high <= low:
        high = low + 1
    raw = (high - low) / max(1, count - 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = min((m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw), default=raw)
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value <= high + step * 0.5:
        ticks.append(round(value, 10))
        value += step
    return ticks


def tick_text(value: float) -> str:
    if abs(value) >= 10_000:
        return f"{value / 1000:.0f}K"
    if abs(value) >= 100 or value == int(value):
        return f"{value:,.0f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _panel(
    x0: float,
    y0: float,
    width: float,
    height: float,
    panel: dict[str, Any],
    x_values: list[int],
    y_min: float,
    y_max: float,
    reference: float | None,
    y_label: str,
) -> list[str]:
    parts: list[str] = []
    left, right, top, bottom = 52, 92, 28, 34
    plot_w, plot_h = width - left - right, height - top - bottom
    ticks = nice_ticks(y_min, y_max)
    lo, hi = ticks[0], ticks[-1]

    def px(x: float) -> float:
        logs = [math.log2(v) for v in x_values]
        span = (max(logs) - min(logs)) or 1
        return x0 + left + (math.log2(x) - min(logs)) / span * plot_w

    def py(y: float) -> float:
        return y0 + top + plot_h - (y - lo) / ((hi - lo) or 1) * plot_h

    parts.append(
        f"<text x='{x0 + left}' y='{y0 + 16}' fill='{INK}' font-size='13' font-weight='600' {FONT}>"
        f"{escape(panel['title'])}</text>"
    )
    for tick in ticks:
        y = py(tick)
        parts.append(
            f"<line x1='{x0 + left}' x2='{x0 + left + plot_w}' y1='{y:.1f}' y2='{y:.1f}' "
            f"stroke='{GRID}' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{x0 + left - 6}' y='{y + 4:.1f}' fill='{MUTED}' font-size='11' "
            f"text-anchor='end' {FONT}>{tick_text(tick)}</text>"
        )
    for x in x_values:
        parts.append(
            f"<text x='{px(x):.1f}' y='{y0 + top + plot_h + 16}' fill='{MUTED}' font-size='11' "
            f"text-anchor='middle' {FONT}>{x}</text>"
        )
    parts.append(
        f"<line x1='{x0 + left}' x2='{x0 + left + plot_w}' y1='{y0 + top + plot_h}' "
        f"y2='{y0 + top + plot_h}' stroke='{AXIS}' stroke-width='1'/>"
    )
    parts.append(
        f"<text x='{x0 + left + plot_w / 2}' y='{y0 + height - 4}' fill='{MUTED}' font-size='11' "
        f"text-anchor='middle' {FONT}>requests in flight</text>"
    )
    if reference is not None and lo <= reference <= hi:
        y = py(reference)
        parts.append(
            f"<line x1='{x0 + left}' x2='{x0 + left + plot_w}' y1='{y:.1f}' y2='{y:.1f}' "
            f"stroke='{INK_2}' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{x0 + left + 4}' y='{y - 5:.1f}' fill='{INK_2}' font-size='10' {FONT}>"
            f"no speculation = {tick_text(reference)}</text>"
        )
    ends = []
    for series in panel["series"]:
        points = [(x, y) for x, y in series["points"] if y is not None]
        if not points:
            continue
        colour = series["colour"]
        path = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(points))
        parts.append(
            f"<path d='{path}' fill='none' stroke='{colour}' stroke-width='2' "
            f"stroke-linejoin='round' stroke-linecap='round'/>"
        )
        for x, y in points:
            parts.append(
                f"<circle cx='{px(x):.1f}' cy='{py(y):.1f}' r='4' fill='{colour}' stroke='{SURFACE}' "
                f"stroke-width='2'><title>{escape(series['name'])}, {x} in flight: "
                f"{tick_text(y)} {escape(y_label)}</title></circle>"
            )
        last_x, last_y = points[-1]
        ends.append([py(last_y), px(last_x), py(last_y), series["name"]])
    # End labels at least 13 px apart; a moved label gets a thin leader line to its line end.
    ends.sort(key=lambda item: float(item[0]))
    for i in range(1, len(ends)):
        ends[i][0] = max(float(ends[i][0]), float(ends[i - 1][0]) + 13.0)
    for label_y, end_x, end_y, name in ends:
        ly, ex, ey, nm = float(label_y), float(end_x), float(end_y), str(name)
        if abs(ly - ey) > 1:
            parts.append(
                f"<line x1='{ex + 5:.1f}' y1='{ey:.1f}' x2='{ex + 12:.1f}' y2='{ly:.1f}' "
                f"stroke='{MUTED}' stroke-width='1'/>"
            )
        parts.append(
            f"<text x='{ex + 14:.1f}' y='{ly + 4:.1f}' fill='{INK_2}' font-size='11' {FONT}>{escape(nm)}</text>"
        )
    return parts


def line_panels(
    panels: list[dict[str, Any]],
    title: str,
    y_label: str,
    x_values: list[int],
    reference: float | None = None,
    columns: int = 2,
) -> str:
    """Small multiples, one panel per workload and precision, with a shared y range."""
    width, height = 400, 270
    values = [y for p in panels for s in p["series"] for _, y in s["points"] if y is not None]
    if reference is not None:
        values.append(reference)
    y_min = min(0.0, *values) if values else 0.0
    y_max = max(values) * 1.05 if values else 1.0
    rows = math.ceil(len(panels) / columns)
    total_w, total_h = width * columns, height * rows + 60
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{total_w}' height='{total_h}' "
        f"viewBox='0 0 {total_w} {total_h}' role='img'><title>{escape(title)}</title>",
        f"<rect width='100%' height='100%' fill='{SURFACE}'/>",
        f"<text x='12' y='22' fill='{INK}' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
    ]
    legend_x = 12
    seen = []
    for panel in panels:
        for series in panel["series"]:
            if series["name"] not in seen:
                seen.append(series["name"])
                parts.append(
                    f"<line x1='{legend_x}' x2='{legend_x + 16}' y1='40' y2='40' "
                    f"stroke='{series['colour']}' stroke-width='2'/>"
                )
                parts.append(
                    f"<text x='{legend_x + 20}' y='44' fill='{INK_2}' font-size='11' {FONT}>"
                    f"{escape(series['name'])}</text>"
                )
                legend_x += 18 + 7 * len(series["name"]) + 14
    for index, panel in enumerate(panels):
        x0 = (index % columns) * width
        y0 = 60 + (index // columns) * height
        parts += _panel(x0, y0, width, height, panel, x_values, y_min, y_max, reference, y_label)
    parts.append("</svg>")
    return "\n".join(parts)


def grouped_bars(groups: list[dict[str, Any]], title: str, y_label: str) -> str:
    """Bars grouped by workload and precision, one bar per method, value on the cap."""
    bar, gap, group_gap = 22, 2, 36
    left, top, bottom = 52, 70, 46
    widths = [max(96, len(g["bars"]) * (bar + gap)) for g in groups]
    plot_w = sum(widths) + group_gap * (len(groups) + 1)
    plot_h = 220
    values = [b["value"] for g in groups for b in g["bars"] if b["value"] is not None]
    ticks = nice_ticks(0, max(values) * 1.1 if values else 1)
    hi = ticks[-1] or 1
    total_w, total_h = max(left + plot_w + 20, 520), top + plot_h + bottom

    def py(v: float) -> float:
        return top + plot_h - v / hi * plot_h

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{total_w}' height='{total_h}' "
        f"viewBox='0 0 {total_w} {total_h}' role='img'><title>{escape(title)}</title>",
        f"<rect width='100%' height='100%' fill='{SURFACE}'/>",
        f"<text x='12' y='22' fill='{INK}' font-size='15' font-weight='600' {FONT}>{escape(title)}</text>",
    ]
    for tick in ticks:
        parts.append(
            f"<line x1='{left}' x2='{left + plot_w}' y1='{py(tick):.1f}' y2='{py(tick):.1f}' "
            f"stroke='{GRID}' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{left - 6}' y='{py(tick) + 4:.1f}' fill='{MUTED}' font-size='11' "
            f"text-anchor='end' {FONT}>{tick_text(tick)}</text>"
        )
    legend_x = 12
    names = []
    for group in groups:
        for b in group["bars"]:
            if b["name"] not in names:
                names.append(b["name"])
                parts.append(f"<rect x='{legend_x}' y='35' width='10' height='10' rx='2' fill='{b['colour']}'/>")
                parts.append(
                    f"<text x='{legend_x + 14}' y='44' fill='{INK_2}' font-size='11' {FONT}>{escape(b['name'])}</text>"
                )
                legend_x += 14 + 7 * len(b["name"]) + 14
    x: float = float(left + group_gap)
    for group, width in zip(groups, widths, strict=True):
        group_start = x
        x += (width - len(group["bars"]) * (bar + gap)) / 2
        for b in group["bars"]:
            if b["value"] is not None:
                y = py(b["value"])
                h = top + plot_h - y
                r = min(4, h)
                path = (
                    f"M{x},{top + plot_h} L{x},{y + r:.1f} Q{x},{y:.1f} {x + r},{y:.1f} "
                    f"L{x + bar - r},{y:.1f} Q{x + bar},{y:.1f} {x + bar},{y + r:.1f} L{x + bar},{top + plot_h} Z"
                )
                parts.append(
                    f"<path d='{path}' fill='{b['colour']}'><title>{escape(group['label'])}, "
                    f"{escape(b['name'])}: {b['value']:.2f} {escape(y_label)}</title></path>"
                )
                parts.append(
                    f"<text x='{x + bar / 2}' y='{y - 4:.1f}' fill='{INK_2}' font-size='10' "
                    f"text-anchor='middle' {FONT}>{b['value']:.2f}</text>"
                )
            x += bar + gap
        parts.append(
            f"<text x='{group_start + width / 2}' y='{top + plot_h + 18}' fill='{MUTED}' font-size='11' "
            f"text-anchor='middle' {FONT}>{escape(group['label'])}</text>"
        )
        x = group_start + width + group_gap
    parts.append(
        f"<line x1='{left}' x2='{left + plot_w}' y1='{top + plot_h}' y2='{top + plot_h}' "
        f"stroke='{AXIS}' stroke-width='1'/>"
    )
    parts.append(f"<text x='{left}' y='{total_h - 8}' fill='{MUTED}' font-size='11' {FONT}>{escape(y_label)}</text>")
    parts.append("</svg>")
    return "\n".join(parts)
