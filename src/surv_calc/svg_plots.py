"""Publication-ready Kaplan-Meier figures as deterministic SVG.

The renderer emits plain SVG 1.1 with no script, no external font or image
reference and no timestamp, so the same inputs always produce the same bytes.
That is what makes the committed gallery file usable as a regression fixture:
if a change moves a pixel, the byte comparison fails.

Layout: a stepped survival panel with censoring ticks, an optional confidence
band per arm, an annotation block (log-rank p, hazard ratio, RMST), and the
aligned "Number at risk" table underneath.
"""

from __future__ import annotations

import math
from typing import Sequence
from xml.sax.saxutils import escape

from .kaplan_meier import KMResult

# Print-safe palette; the first two stay distinguishable in grey-scale.
PALETTE = ("#1f4e79", "#b03a2e", "#1e8449", "#7d3c98", "#b9770e", "#117a65")

_FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def _num(value: float, digits: int = 2) -> str:
    """Stable number formatting: never scientific, never negative zero."""
    text = f"{value:.{digits}f}"
    if text.startswith("-0.") and float(text) == 0.0:
        text = text[1:]
    return text


def _escape(text: str) -> str:
    return escape(text, {"'": "&apos;", '"': "&quot;"})


def nice_ticks(high: float, target: int = 6) -> list[float]:
    """Round tick positions covering at least ``[0, high]`` with 1/2/5 steps."""
    if high <= 0:
        return [0.0, 1.0]
    raw = high / target
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = 10 * magnitude
    for candidate in (1, 2, 2.5, 5, 10):
        if raw <= candidate * magnitude:
            step = candidate * magnitude
            break
    count = int(math.ceil(high / step - 1e-9))
    ticks = [round(i * step, 10) for i in range(count + 1)]
    return ticks


def _upper_lower(km: KMResult, axis_max: float):
    """Stepped coordinate lists for the confidence band, in data units."""
    upper = [(0.0, 1.0)]
    lower = [(0.0, 1.0)]
    high = low = 1.0
    for point in km.points:
        if point.time > axis_max:
            break
        if point.ci_high is None or point.ci_low is None:
            continue
        upper.append((point.time, high))
        upper.append((point.time, point.ci_high))
        lower.append((point.time, low))
        lower.append((point.time, point.ci_low))
        high, low = point.ci_high, point.ci_low
    upper.append((axis_max, high))
    lower.append((axis_max, low))
    return upper, lower


def render_km_svg(
    fits: dict[str, KMResult],
    xmax: float | None = None,
    title: str = "Kaplan-Meier survival estimates",
    x_label: str = "Time (months)",
    y_label: str = "Survival probability",
    show_ci: bool = False,
    annotations: Sequence[str] = (),
    risk_table: bool = True,
    width: int = 900,
) -> str:
    """Render one or more fitted curves into a self-contained SVG document."""
    labels = sorted(fits)
    if not labels:
        raise ValueError("at least one curve is required")

    data_max = float(xmax if xmax is not None else max(f.max_time for f in fits.values()))
    ticks = nice_ticks(data_max)
    axis_max = ticks[-1]
    tick_decimals = 0 if ticks[1] - ticks[0] >= 1.0 else 2

    left, right = 96, 28
    plot_top, plot_height = 62, 322
    plot_width = width - left - right
    axis_y = plot_top + plot_height

    row_height = 21
    table_top = axis_y + 96
    height = table_top + (row_height * len(labels) if risk_table else 0) + 44

    def px_x(value: float) -> float:
        return left + plot_width * (value / axis_max)

    def px_y(value: float) -> float:
        return plot_top + plot_height * (1.0 - value)

    def path_of(points: list[tuple[float, float]], close: bool = False) -> str:
        head = f"M {_num(px_x(points[0][0]))} {_num(px_y(points[0][1]))}"
        body = " ".join(f"L {_num(px_x(x))} {_num(px_y(y))}" for x, y in points[1:])
        return f"{head} {body}" + (" Z" if close else "")

    out: list[str] = []
    add = out.append
    add('<?xml version="1.0" encoding="UTF-8"?>')
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="svg-title svg-desc">'
    )
    add(f'<title id="svg-title">{_escape(title)}</title>')
    add(
        '<desc id="svg-desc">Kaplan-Meier survival curves with a number-at-risk table, '
        "drawn from synthetic demonstration data.</desc>"
    )
    add(
        "<style>"
        ".axis,.tick{stroke:#2b2b2b;fill:none}"
        ".axis{stroke-width:1.1}"
        ".tick{stroke-width:1}"
        ".grid{stroke:#e3e6ea;stroke-width:1}"
        f".lbl{{font-family:{_FONT};font-size:12px;fill:#2b2b2b}}"
        f".anno{{font-family:{_FONT};font-size:12px;fill:#1a1a1a}}"
        f".foot{{font-family:{_FONT};font-size:10px;fill:#6b6b6b}}"
        "</style>"
    )
    add(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')

    # -- grid, axes, ticks -------------------------------------------------
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = _num(px_y(value))
        add(f'<line class="grid" x1="{left}" y1="{y}" x2="{_num(px_x(axis_max))}" y2="{y}"/>')
        add(
            f'<text class="lbl" x="{left - 10}" y="{_num(px_y(value) + 4)}" '
            f'text-anchor="end">{_num(value, 2)}</text>'
        )
    for value in ticks:
        add(
            f'<line class="grid" x1="{_num(px_x(value))}" y1="{plot_top}" '
            f'x2="{_num(px_x(value))}" y2="{axis_y}"/>'
        )
    add(f'<line class="axis" x1="{left}" y1="{axis_y}" x2="{_num(px_x(axis_max))}" y2="{axis_y}"/>')
    add(f'<line class="axis" x1="{left}" y1="{plot_top}" x2="{left}" y2="{axis_y}"/>')
    for value in ticks:
        add(
            f'<line class="tick" x1="{_num(px_x(value))}" y1="{axis_y}" '
            f'x2="{_num(px_x(value))}" y2="{axis_y + 5}"/>'
        )
        add(
            f'<text class="lbl" x="{_num(px_x(value))}" y="{axis_y + 20}" '
            f'text-anchor="middle">{_num(value, tick_decimals)}</text>'
        )
    add(
        f'<text class="lbl" x="{_num(left + plot_width / 2)}" y="{axis_y + 44}" '
        f'font-size="13" text-anchor="middle">{_escape(x_label)}</text>'
    )
    add(
        f'<text class="lbl" x="{left - 64}" y="{_num(plot_top + plot_height / 2)}" font-size="13" '
        f'text-anchor="middle" transform="rotate(-90 {left - 64} '
        f'{_num(plot_top + plot_height / 2)})">{_escape(y_label)}</text>'
    )
    add(
        f'<text class="lbl" x="{left}" y="34" font-size="14" font-weight="600">'
        f"{_escape(title)}</text>"
    )

    # -- curves ------------------------------------------------------------
    add('<g id="curves">')
    for index, label in enumerate(labels):
        km = fits[label]
        colour = PALETTE[index % len(PALETTE)]
        if show_ci:
            upper, lower = _upper_lower(km, axis_max)
            band = (
                path_of(upper)
                + " L "
                + " L ".join(
                    f"{_num(px_x(x))} {_num(px_y(y))}" for x, y in list(reversed(lower))[1:]
                )
                + " Z"
            )
            add(f'<path d="{band}" fill="{colour}" fill-opacity="0.11" stroke="none"/>')
        add(
            f'<path d="{path_of(_step_points(km, axis_max))}" fill="none" stroke="{colour}" '
            f'stroke-width="2" stroke-linejoin="round"/>'
        )
        marks = []
        for censor_time in km.censor_times:
            if censor_time > axis_max:
                continue
            x = _num(px_x(censor_time))
            y = px_y(km.at(censor_time).survival)
            marks.append(
                f'<line x1="{x}" y1="{_num(y - 4)}" x2="{x}" y2="{_num(y + 4)}" '
                f'stroke="{colour}" stroke-width="1.4"/>'
            )
        if marks:
            add(f'<g id="censor-{index}">' + "".join(marks) + "</g>")
    add("</g>")

    # -- legend ------------------------------------------------------------
    # Bottom-left inside the panel: early follow-up always sits high, so this
    # corner is empty for a decreasing survival curve and never collides with
    # the annotation block in the top-right.
    legend_x = left + 14
    legend_y = axis_y - 16 - (len(labels) - 1) * 20
    for index, label in enumerate(labels):
        y = legend_y + index * 20
        colour = PALETTE[index % len(PALETTE)]
        km = fits[label]
        add(
            f'<line x1="{_num(legend_x)}" y1="{_num(y)}" x2="{_num(legend_x + 22)}" '
            f'y2="{_num(y)}" stroke="{colour}" stroke-width="2"/>'
        )
        add(
            f'<text class="lbl" x="{_num(legend_x + 30)}" y="{_num(y + 4)}">'
            f"{_escape(label)} (n={km.n}, events={km.events})</text>"
        )

    # -- annotations -------------------------------------------------------
    if annotations:
        base_x = _num(px_x(axis_max) - 12)
        for index, line in enumerate(annotations):
            add(
                f'<text class="anno" x="{base_x}" y="{plot_top + 18 + index * 18}" '
                f'text-anchor="end">{_escape(line)}</text>'
            )

    # -- risk table --------------------------------------------------------
    if risk_table:
        add('<g id="risk-table">')
        add(
            f'<text class="lbl" x="8" y="{table_top - 16}" font-weight="600">'
            f"Number at risk</text>"
        )
        for index, label in enumerate(labels):
            km = fits[label]
            y = table_top + index * row_height
            add(
                f'<text class="lbl" x="{left - 10}" y="{y}" text-anchor="end">'
                f"{_escape(label)}</text>"
            )
            for value in ticks:
                add(
                    f'<text class="lbl" x="{_num(px_x(value))}" y="{y}" '
                    f'text-anchor="middle">{km.number_at_risk(value)}</text>'
                )
        add("</g>")

    add(
        f'<text class="foot" x="{left}" y="{height - 18}">'
        "Synthetic demonstration data only; not a clinical result.</text>"
    )
    add("</svg>")
    return "\n".join(out) + "\n"


def _step_points(km: KMResult, axis_max: float) -> list[tuple[float, float]]:
    """Vertices of the right-continuous step function, extended to ``axis_max``."""
    points = [(0.0, 1.0)]
    previous = 1.0
    for point in km.points:
        if point.time > axis_max:
            break
        points.append((point.time, previous))
        points.append((point.time, point.survival))
        previous = point.survival
    points.append((axis_max, previous))
    return points


def write_km_svg(path: str, *args, **kwargs) -> str:
    """Render and write in one step; returns the SVG text."""
    svg = render_km_svg(*args, **kwargs)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(svg)
    return svg
