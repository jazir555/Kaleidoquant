# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Draw a two-column terminal replay with native SVG text and discrete animation."""

from collections import defaultdict
import re
from xml.etree import ElementTree as ET

from .terminal_gif import (
    BACKGROUND, CELL, FOREGROUND, HEIGHT, MARGIN, STYLES, WIDTH, frame_cells, replay_times, row_layout, static_cells,
)


def _color(rgb):
    return "#%02x%02x%02x" % rgb


def _draw_cells(parent, cells, row_height):
    for col, row, value, style in cells:
        x, y = MARGIN + CELL * col, MARGIN + row_height * row
        width = CELL * len(value)
        if style:
            ET.SubElement(parent, "rect", x=str(x), y=str(y), width=str(width), height=str(row_height),
                          fill=_color(STYLES[style][0]))
        if value.strip():
            text = ET.SubElement(parent, "text", x=str(x), y=str(y + row_height - 4), textLength=str(width),
                                 lengthAdjust="spacingAndGlyphs")
            if style:
                text.set("fill", _color(STYLES[style][1]))
            # ElementTree escapes markup. XML 1.0 also excludes certain control characters.
            text.text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "\ufffd", value)


def _number(value):
    return f"{value:.12f}".rstrip("0").rstrip(".") or "0"


def render_svg(run, destination):
    """Loop the recorded arrivals at real speed and show the final state with reduced motion."""
    fixed = list(static_cells(run))
    times, ends = replay_times(run)
    body_rows, row_height = row_layout(run.get("engine") == "sglang")
    ticks = sorted({0.0, *times[0], *times[1], *ends})
    duration = ticks[-1] + (3 if run.get("engine") == "sglang" else 5)

    # A text span often survives many arrivals. Draw it once for each interval it stays on screen.
    intervals = defaultdict(list)
    active = {}
    for t in ticks:
        cells = list(frame_cells(run, times, t))
        current = set(cells)
        for cell in list(active):
            if cell not in current:
                intervals[active.pop(cell), t].append(cell)
        for cell in cells:
            active.setdefault(cell, t)
    for cell, start in active.items():
        intervals[start, duration].append(cell)

    svg = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg", "viewBox": f"0 0 {WIDTH} {HEIGHT}",
        "width": str(WIDTH), "height": str(HEIGHT), "role": "img", "aria-labelledby": "title desc",
        "font-family": "Menlo, Consolas, 'DejaVu Sans Mono', monospace", "font-size": "18",
        "fill": _color(FOREGROUND), "xml:space": "preserve",
    })
    svg.append(ET.Comment(" SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
                          "All rights reserved.\n       SPDX-License-Identifier: MIT "))
    ET.SubElement(svg, "title", id="title").text = "Autoregressive and SoloSpec decoding"
    ET.SubElement(svg, "desc", id="desc").text = (
        "The left column shows the base model. The right column highlights SoloSpec blocks as they arrive. "
        + " / ".join(cell[2] for cell in cells if cell[1] == 5 + body_rows)
    )
    ET.SubElement(svg, "style").text = (
        "text { white-space: pre; font-variant-ligatures: none; }\n"
        "@media (prefers-reduced-motion: reduce) { .motion { display: none; } .still { display: inline; } }"
    )
    ET.SubElement(svg, "rect", width=str(WIDTH), height=str(HEIGHT), fill=_color(BACKGROUND))
    _draw_cells(svg, fixed, row_height)
    motion = ET.SubElement(svg, "g", {"class": "motion"})
    for (start, end), visible in sorted(intervals.items()):
        # The base visibility also makes the completed output readable in non-animating viewers.
        group = ET.SubElement(motion, "g", visibility="visible" if end == duration else "hidden")
        states = [(0, "visible" if start == 0 else "hidden")]
        if start > 0:
            states.append((start / duration, "visible"))
        if end < duration:
            states.append((end / duration, "hidden"))
        states.append((1, states[-1][1]))
        ET.SubElement(group, "animate", attributeName="visibility", calcMode="discrete", repeatCount="indefinite",
                      dur=_number(duration) + "s", keyTimes=";".join(_number(t) for t, _ in states),
                      values=";".join(value for _, value in states))
        _draw_cells(group, visible, row_height)
    still = ET.SubElement(svg, "g", {"class": "still", "display": "none"})
    _draw_cells(still, cells, row_height)
    ET.indent(svg)
    ET.ElementTree(svg).write(destination, encoding="utf-8", xml_declaration=True)
