"""Draw tinygpt's loss curve from log.jsonl to a PNG, with AppKit (no plotting library).

    .venv/bin/python scripts/plot_loss.py nanogpt/out/tinystories-450m/log.jsonl \\
        nanogpt/docs/loss-tinystories-450m.png --title "tinygpt small, TinyStories 450 MB"

Plots the training loss (every log step, light) and the train/val evaluation losses (every
eval, bold). Uses the main Jarvis environment (PyObjC); nanogpt itself stays torch + numpy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

W, H, L, R, T, B = 900, 520, 70, 30, 50, 60


def read(log: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float, float]]]:
    steps, evals = [], []
    for line in log.read_text().splitlines():
        e = json.loads(line)
        if "loss" in e:
            steps.append((e["iter"], e["loss"]))
        if "val_loss" in e:
            evals.append((e["iter"], e["train_loss"], e["val_loss"]))
    # a resumed run repeats a few steps; keep the last value for each step
    return sorted(dict(steps).items()), sorted({i: (i, t, v) for i, t, v in evals}.values())


def plot(log: Path, out: Path, title: str) -> Path:
    from AppKit import (
        NSBezierPath,
        NSBitmapImageRep,
        NSCalibratedRGBColorSpace,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSGraphicsContext,
        NSMakePoint,
        NSMakeRect,
        NSPNGFileType,
        NSString,
    )

    steps, evals = read(log)
    xmax = max(s for s, _ in steps) if steps else max(i for i, _, _ in evals)
    ys = [v for _, v in steps if v < 6] + [v for _, t, v in evals if v < 6]
    ymin, ymax = math.floor(min(ys) * 2) / 2, math.ceil(max(ys))

    def px(x, y):
        return (L + (W - L - R) * x / xmax, B + (H - T - B) * (y - ymin) / (ymax - ymin))

    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
        None, W * 2, H * 2, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0
    )
    rep.setSize_((W, H))
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))

    def colour(r, g, b, a=1.0):
        return NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, a)

    def text(s, x, y, size=12, c=(0.2, 0.2, 0.25), bold=False):
        font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
        NSString.stringWithString_(s).drawAtPoint_withAttributes_(
            NSMakePoint(x, y),
            {NSFontAttributeName: font, NSForegroundColorAttributeName: colour(*c)},
        )

    def line(points, c, width):
        if len(points) < 2:
            return
        path = NSBezierPath.bezierPath()
        path.moveToPoint_(NSMakePoint(*px(*points[0])))
        for p in points[1:]:
            path.lineToPoint_(NSMakePoint(*px(*p)))
        path.setLineWidth_(width)
        colour(*c).setStroke()
        path.stroke()

    try:
        colour(1, 1, 1).setFill()
        NSBezierPath.fillRect_(NSMakeRect(0, 0, W, H))
        text(title, L, H - 34, 16, bold=True)
        y = ymin
        while y <= ymax + 1e-9:  # horizontal grid
            _, gy = px(0, y)
            colour(0, 0, 0, 0.07).setFill()
            NSBezierPath.fillRect_(NSMakeRect(L, gy, W - L - R, 1))
            text(f"{y:.1f}", L - 34, gy - 7, 11)
            y += 0.5
        for k in range(0, xmax + 1, max(1000, (xmax // 8) // 1000 * 1000)):
            gx, _ = px(k, ymin)
            text(f"{k // 1000}k" if k else "0", gx - 8, B - 22, 11)
        text("step", W - R - 30, B - 42, 11)
        text("loss", 14, H - T - 4, 11)
        line([(s, v) for s, v in steps if v < 6], (0.25, 0.55, 0.95, 0.35), 1.0)
        line([(i, t) for i, t, _ in evals if t < 6], (0.15, 0.45, 0.9), 2.4)
        line([(i, v) for i, _, v in evals if v < 6], (0.95, 0.45, 0.15), 2.4)
        lx = W - R - 250
        for k, (label, c) in enumerate([("train loss (each logged step)", (0.25, 0.55, 0.95, 0.5)),
                                        ("train loss (eval)", (0.15, 0.45, 0.9)),
                                        ("val loss (eval)", (0.95, 0.45, 0.15))]):  # fmt: skip
            yy = H - T - 20 - 18 * k
            colour(*c).setFill()
            NSBezierPath.fillRect_(NSMakeRect(lx, yy + 5, 22, 3))
            text(label, lx + 30, yy, 11)
        if evals:
            i, t, v = evals[-1]
            text(f"final (step {i}): train {t:.3f}, val {v:.3f}", L + 10, B + 10, 12, bold=True)
    finally:
        NSGraphicsContext.restoreGraphicsState()
    out.parent.mkdir(parents=True, exist_ok=True)
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(
        str(out), True
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default="tinygpt loss")
    a = ap.parse_args()
    print(plot(a.log, a.out, a.title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
