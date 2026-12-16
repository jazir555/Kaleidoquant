# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Replay recorded token arrivals as a two-column terminal GIF."""

import argparse
from bisect import bisect_right
from itertools import groupby
import json
import math
from pathlib import Path
import textwrap

from .replay import TraceReader


BACKGROUND = (24, 24, 27)
FOREGROUND = (211, 211, 215)
STYLES = [(BACKGROUND, FOREGROUND), ((134, 174, 0), (0, 0, 0)),
          ((0, 95, 175), (255, 255, 255))]
COLUMNS, LANE_WIDTH, BODY_ROWS = 120, 58, 16
CELL, ROW, MARGIN = 11, 24, 12
WIDTH, HEIGHT = 1344, 648
LANES = ("ar", "blocks")


def row_layout(streamed):
    """Return the number of body rows and the pixel height of a text row."""
    return (20, 21) if streamed else (BODY_ROWS, ROW)


def terminal_font(path):
    from PIL import ImageFont

    for name in ([path] if path else ["Menlo.ttc", "DejaVuSansMono.ttf", "consola.ttf"]):
        try:
            return ImageFont.truetype(name, 18)
        except OSError:
            continue
    raise ValueError("Pass --font with the path to a monospace TrueType font.")


def styled_lines(events, colored, *, streamed=False):
    final = events[-1]["text"] if events else ""
    if not streamed:
        # Local tokenizers can revise an incomplete UTF-8 suffix.
        final = final.rstrip("\ufffd")
    end = 0
    style = 0
    lines = [[]]
    for i, event in enumerate(events):
        visible = event["text"] if streamed else event["text"].rstrip("\ufffd")
        new_end = min(len(final), max(end, len(visible)))
        if streamed:
            # A detokenizer update with no new IDs still belongs to the preceding block.
            if colored and event["ids"]:
                style = 2 if style == 1 else 1
        else:
            style = 1 + ((i - 1) % 2) if colored and not event.get("prefill") else 0
        for ch in final[end:new_end].replace("\t", "    "):
            if ch == "\n":
                lines.append([])
                continue
            line = lines[-1]
            line.append((ch, style))
            if len(line) > LANE_WIDTH:
                cut = next((j + 1 for j in range(LANE_WIDTH - 1, -1, -1) if line[j][0] == " "), LANE_WIDTH)
                lines[-1:] = [line[:cut], line[cut:]]
        end = new_end
    body_rows, _ = row_layout(streamed)
    return lines[-body_rows:]


def palette():
    from PIL import Image

    # Reserve antialiasing shades for all three terminal text/background pairs.
    colors = []
    for bg, fg in STYLES:
        for i in range(64):
            colors.extend(round(a + (b - a) * i / 63) for a, b in zip(bg, fg))
    swatch = Image.new("P", (1, 1))
    swatch.putpalette(colors + [0] * (768 - len(colors)))
    return swatch


def lane_status(run, lane, shown, t):
    tokens = sum(len(event["ids"]) for event in shown)
    streamed = run.get("engine") == "sglang"
    end = run.get("ar_end" if lane == "ar" else "spec_end")
    status = f"{tokens} token{'s' if tokens != 1 else ''}"
    if lane == "ar" and not streamed:
        steps = len(shown)
        if end is not None and t >= end and run.get("ar_terminal_id") is not None:
            steps += 1  # The final AR forward produced EOS.
        unit = "step" if end is not None and "ar_terminal_id" in run else "visible step"
        status += f" in {steps} {unit}{'s' if steps != 1 else ''}"
    elif lane == "blocks":
        verified = ([event for event in shown if event["ids"]] if streamed
                    else [event for event in shown if not event.get("prefill")])
        blocks = len(verified)
        status += f" in {blocks} block{'s' if blocks != 1 else ''}"
        if blocks:
            committed = sum(len(event["ids"]) for event in verified)
            unit = "/block" if streamed else " per block"
            status += f" ({committed / blocks:.1f}{unit})"
    if end is None:
        if not run[lane]:
            return status + ", timing unavailable"
        end = run[lane][-1]["time"]
    elapsed = min(t, end)
    status += f", {elapsed:.2f} s" if streamed else f", {elapsed:.1f} s"
    if elapsed > 0:
        status += f", {tokens / elapsed:.1f} tok/s"
    return status


def _finish_text(reason):
    if isinstance(reason, dict):
        reason = reason.get("type")
    return {"stop": "met a stop condition", "length": "reached the cap"}.get(reason, "has no reported finish reason")


def replay_labels(run):
    if run.get("engine") == "sglang":
        sampling = run["sampling"]
        if sampling["temperature"] <= 0:
            raise ValueError("The sampled SGLang replay requires a positive temperature.")
        rounds = run.get("verified_rounds")
        spec_label = "SoloSpec | Each color marks one streamed block"
        if rounds is not None:
            if type(rounds) is not int or rounds != sum(bool(event["ids"]) for event in run["blocks"]):
                raise ValueError("The verified round count must match the streamed SoloSpec blocks.")
            spec_label = "SoloSpec | Each color marks one verified LiteTree block"
        model = run.get("target", "Qwen3.8-27B").rsplit("/", 1)[-1]
        ar_finish = _finish_text(run.get("ar_finish_reason"))
        spec_finish = _finish_text(run.get("spec_finish_reason"))
        notes = [
            f"{model}, SGLang, {run['hardware']}. Each decoder samples separately at temperature {sampling['temperature']:g}, "
            f"top-k {sampling['top_k']}, top-p {sampling['top_p']:g}, seed {sampling['sampling_seed']}.",
            f"Cap {sampling['max_new_tokens']} tokens. AR {ar_finish}. SoloSpec {spec_finish}. "
            "Counts include any returned stop ID.",
            "1x replay of client arrivals. Timers run from request start through stream completion. Final frame held for 3 s.",
        ]
        return "AR | Base model only", spec_label, notes

    ar_ids, spec_ids = ([token for event in run[lane] for token in event["ids"]] for lane in ("ar", "blocks"))
    if not run.get("matches") or ar_ids != spec_ids:
        raise ValueError("A greedy replay requires identical token IDs.")
    mode = (f"Greedy decoding. All {len(ar_ids)} output token IDs match." if ar_ids
            else "Greedy decoding. Neither run emitted a visible token.")
    measured = all(run.get(key) is not None for key in ("ar_end", "spec_end"))
    timing_note = ("Both runs use the same GPU and replay at their measured speeds." if measured
                   else "Where an end time is missing, elapsed time stops at the last recorded event.")
    return ("AR: base model only, 1 forward pass per step", "SoloSpec: each color marks one verified block",
            [mode, "Qwen3.8-27B, eager PyTorch. " + timing_note])


def replay_times(run):
    ends = [run[key] for key in ("ar_end", "spec_end") if run.get(key) is not None]
    times = [[event["time"] for event in run[lane]] for lane in LANES]
    if run.get("engine") == "sglang":
        for events, end_key in zip(times, ("ar_end", "spec_end")):
            timespan = [0, *events, run[end_key]]
            if any(t is None or not math.isfinite(t) for t in timespan) or timespan != sorted(timespan):
                raise ValueError("SGLang arrivals must fall in chronological order inside the measured request.")
    return times, ends


def static_cells(run):
    ar_label, spec_label, notes = replay_labels(run)
    body_rows, _ = row_layout(run.get("engine") == "sglang")
    yield 0, 0, ("Prompt: " + " ".join(run["prompt"].split()))[:COLUMNS], 0
    for row in (1, 3, 4 + body_rows):
        yield 0, row, "-" * COLUMNS, 0
    yield 0, 2, ar_label, 0
    yield 61, 2, spec_label, 0
    for row in [2, *range(4, 4 + body_rows), 5 + body_rows]:
        yield 59, row, "|", 0
    row = 6 + body_rows
    for note in notes:
        for line in textwrap.wrap(note, COLUMNS):
            yield 0, row, line, 0
            row += 1


def frame_cells(run, times, t):
    streamed = run.get("engine") == "sglang"
    body_rows, _ = row_layout(streamed)
    for i, lane in enumerate(LANES):
        shown = run[lane][:bisect_right(times[i], t)]
        start_col = 61 * i
        lines = styled_lines(shown, colored=(lane == "blocks"), streamed=streamed)
        for row, line in enumerate(lines, 4):
            col = start_col
            for style, group in groupby(line, key=lambda item: item[1]):
                text = "".join(ch for ch, _ in group)
                yield col, row, text, style
                col += len(text)
        yield start_col, 5 + body_rows, lane_status(run, lane, shown, t), 0


def render(run, destination, font):
    from PIL import Image, ImageDraw

    fixed = list(static_cells(run))
    times, ends = replay_times(run)
    _, row_height = row_layout(run.get("engine") == "sglang")
    # Browsers slow down GIF frames shorter than 20 ms. Coalesce nearby arrivals.
    ticks = sorted({0, *(2 * math.ceil(t * 50) for seq in [*times, ends] for t in seq)})
    swatch = palette()
    frames = []
    for tick in ticks:
        t = tick / 100
        frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(frame)

        def put(col, row, text, style=0):
            x, y = MARGIN + CELL * col, MARGIN + row_height * row
            bg, fg = STYLES[style]
            if style:
                draw.rectangle((x, y, x + CELL * len(text) - 1, y + row_height - 1), fill=bg)
            # Keep ANSI character-cell positions even on systems with fractional font advances.
            for j, char in enumerate(text):
                if char != " ":
                    draw.text((x + CELL * j, y + row_height - 21), char, font=font, fill=fg)

        for cell in fixed:
            put(*cell)
        for cell in frame_cells(run, times, t):
            put(*cell)
        frames.append(frame.quantize(palette=swatch, dither=Image.Dither.NONE))
    hold_ms = 3000 if run.get("engine") == "sglang" else 5000
    durations = [10 * (b - a) for a, b in zip(ticks, ticks[1:])] + [hold_ms]
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", help="Monospace font path (Menlo is used for the README recording).")
    args = parser.parse_args()
    reader = TraceReader()
    reader.feed(args.trace.read_text(encoding="utf-8"))
    render(json.loads("".join(reader.parts)), args.output, terminal_font(args.font))


if __name__ == "__main__":
    main()
