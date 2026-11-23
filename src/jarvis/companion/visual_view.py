"""Paints a Visual (jarvis.visuals) with AppKit: our own drawing code, no images or assets.

`draw_visual` draws into whatever graphics context is current, so the same code fills the
companion's visual panel and `render_png` (previews, `jarvis show`). Layout comes from the
pure functions in jarvis.visuals; this file only turns marks into shapes and text.
"""

from __future__ import annotations

from pathlib import Path

import objc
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
    NSView,
)

from jarvis.visuals import (
    HEADER,
    PAD,
    Visual,
    layout_chart,
    layout_list,
    layout_timeline,
    timeline_hours,
)

BG = (0.07, 0.08, 0.11, 0.94)
CARD = (0.13, 0.15, 0.20, 1.0)
TEXT = (0.93, 0.95, 0.98, 1.0)
MUTED = (0.62, 0.67, 0.76, 1.0)
ACCENTS = [(0.25, 0.80, 1.00), (0.35, 0.95, 0.65), (1.00, 0.72, 0.25), (0.78, 0.55, 1.00),
           (1.00, 0.45, 0.55)]  # fmt: skip


def _c(rgba):
    r, g, b, *a = rgba
    return NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, a[0] if a else 1.0)


def _text(s: str, x: float, y: float, size: float = 12, colour=TEXT, bold=False, max_w=None):
    font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
    attrs = {NSFontAttributeName: font, NSForegroundColorAttributeName: _c(colour)}
    ns = NSString.stringWithString_(s)
    if max_w is not None:  # trim with an ellipsis to fit
        while len(s) > 1 and ns.sizeWithAttributes_(attrs).width > max_w:
            s = s[:-2] + "…"
            ns = NSString.stringWithString_(s)
    ns.drawAtPoint_withAttributes_(NSMakePoint(x, y), attrs)


def _text_box(s: str, x: float, y: float, w: float, h: float, size: float = 11, colour=TEXT):
    """Wrapped text inside a box (top-aligned by AppKit's string drawing)."""
    attrs = {NSFontAttributeName: NSFont.systemFontOfSize_(size),
             NSForegroundColorAttributeName: _c(colour)}  # fmt: skip
    NSString.stringWithString_(s).drawInRect_withAttributes_(NSMakeRect(x, y, w, h), attrs)


def _round_rect(x, y, w, h, r, colour):
    _c(colour).setFill()
    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r).fill()


def draw_visual(v: Visual, w: float, h: float) -> None:
    _round_rect(0, 0, w, h, 14, BG)
    _text(v.title, PAD, h - HEADER + 4, 15, TEXT, bold=True, max_w=w - 2 * PAD)
    if v.kind == "chart":
        _chart(v, w, h)
    elif v.kind == "timeline":
        _timeline(v, w, h)
    elif v.kind == "list":
        _list(v, w, h)


def _chart(v, w, h):
    for i, m in enumerate(layout_chart(v, w, h)):
        _text(m.label, PAD, m.y + m.h / 2 - 7, 12, MUTED, max_w=m.x - PAD - 8)
        _round_rect(m.x, m.y, m.w, m.h, min(6, m.h / 2), (*ACCENTS[i % len(ACCENTS)], 0.9))
        _text(m.value, m.x + m.w + 6, m.y + m.h / 2 - 7, 12, TEXT, bold=True)


def _timeline(v, w, h):
    marks = layout_timeline(v, w, h)
    days, seen = [], set()
    for m in marks:
        if m.extra not in seen:
            seen.add(m.extra)
            days.append((m.x, m.w, m.extra))
    for y, label in timeline_hours(v, w, h):  # hour marks in the left gutter
        _text(label, PAD - 4, y - 7, 10, MUTED)
        _c((1, 1, 1, 0.06)).setFill()
        NSBezierPath.fillRect_(NSMakeRect(PAD + 40, y, w - 2 * PAD - 40, 1))
    for x, cw, day in days:  # day headers
        _text(day, x, h - HEADER - PAD - 12, 12, TEXT, bold=True, max_w=cw)
    for i, m in enumerate(marks):
        colour = ACCENTS[i % len(ACCENTS)]
        _round_rect(m.x, m.y, m.w, m.h, 7, (*colour, 0.22))
        _round_rect(m.x, m.y, 4, m.h, 2, (*colour, 1.0))  # left accent bar
        _text(m.value, m.x + 10, m.y + m.h - 17, 11, colour, bold=True, max_w=m.w - 14)
        if m.h > 30:
            _text_box(m.label, m.x + 10, m.y + 4, m.w - 14, m.h - 24, 11, TEXT)


def _list(v, w, h):
    for m in layout_list(v, w, h):
        done = m.extra == "done"
        _round_rect(m.x, m.y + 3, m.w, m.h - 6, 8, CARD)
        box = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(m.x + 10, m.y + m.h / 2 - 7, 14, 14), 4, 4)  # fmt: skip
        box.setLineWidth_(1.5)
        _c((*ACCENTS[1], 1.0) if done else MUTED).setStroke()
        box.stroke()
        if done:  # a tick
            tick = NSBezierPath.bezierPath()
            tick.moveToPoint_(NSMakePoint(m.x + 13, m.y + m.h / 2))
            tick.lineToPoint_(NSMakePoint(m.x + 16.5, m.y + m.h / 2 - 3.5))
            tick.lineToPoint_(NSMakePoint(m.x + 21.5, m.y + m.h / 2 + 4))
            tick.setLineWidth_(2)
            tick.stroke()
        when_w = 120 if m.value else 0
        _text(m.label, m.x + 34, m.y + m.h / 2 - 8, 13, MUTED if done else TEXT,
              max_w=m.w - 44 - when_w)  # fmt: skip
        if m.value:
            _text(m.value, m.x + m.w - when_w, m.y + m.h / 2 - 8, 11, MUTED, max_w=when_w - 8)


def size_for(v: Visual) -> tuple[float, float]:
    if v.kind == "timeline":
        days = len({e.start.date() for e in v.events})
        return max(360.0, 40 + 180 * days), 360.0
    n = len(v.bars) if v.kind == "chart" else len(v.items)
    return 420.0, HEADER + 2 * PAD + 34 * max(2, n)


def render_png(v: Visual, path: Path, scale: float = 2.0) -> Path:
    w, h = size_for(v)
    make = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_  # noqa: E501
    px_w, px_h = int(w * scale), int(h * scale)
    rep = make(None, px_w, px_h, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    rep.setSize_((w, h))
    ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(ctx)
    try:
        draw_visual(v, w, h)
    finally:
        NSGraphicsContext.restoreGraphicsState()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(
        str(path), True
    )
    return path


class VisualView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(VisualView, self).initWithFrame_(frame)
        if self is not None:
            self.visual = None
        return self

    def isOpaque(self):
        return False

    def drawRect_(self, rect):
        if self.visual is not None:
            b = self.bounds()
            draw_visual(self.visual, b.size.width, b.size.height)
