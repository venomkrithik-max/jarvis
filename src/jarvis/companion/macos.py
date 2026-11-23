"""The PyObjC layer: a listen-only key tap, the orb panel, the typed box and confirm dialogs.

Kept thin on purpose: gestures, orb state and the answer loop are pure Python elsewhere and
unit-tested; this file only wires AppKit to them. Everything here runs on the main thread
(AppKit's rule); the engine's worker thread talks to it through OrbModel (polled 30x a second)
and `callAfter` for dialogs.

Privacy and safety:
- The tap is **listen-only** (kCGEventTapOptionListenOnly): it can't block, change or inject
  keys. It reads modifier flags and, for other keys, only "a key went down" plus whether it
  was Esc. Characters are never read or kept.
- The orb ignores the mouse (clicks pass through) and never takes focus.
- Jarvis never clicks or types in other apps.
"""

from __future__ import annotations

import threading
import time

import objc
import Quartz
from AppKit import (
    NSAlert,
    NSAlertFirstButtonReturn,
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSColor,
    NSFont,
    NSGradient,
    NSMakePoint,
    NSMakeRect,
    NSPanel,
    NSRunLoop,
    NSRunLoopCommonModes,
    NSScreen,
    NSStatusWindowLevel,
    NSTextField,
    NSTimer,
    NSView,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowCollectionBehaviorIgnoresCycle,
    NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskClosable,
    NSWindowStyleMaskNonactivatingPanel,
    NSWindowStyleMaskTitled,
    NSWorkspace,
    NSZeroPoint,
)
from Foundation import NSObject
from PyObjCTools import AppHelper

from jarvis.companion import gestures as g
from jarvis.companion.state import SIZES, Animator

MARGIN = 24
ESC_KEYCODE = 53
FPS = 30


def listen_access(request: bool = False) -> bool:
    """Input Monitoring for this process (the app you run Jarvis from). `request` shows the
    system prompt the first time and adds the app to the list in System Settings."""
    if Quartz.CGPreflightListenEventAccess():
        return True
    if request:
        Quartz.CGRequestListenEventAccess()
    return False


def _colour(rgb, alpha):
    return NSColor.colorWithCalibratedRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], alpha)


def _circle(cx, cy, r):
    return NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))


def _mix(rgb, other, t):
    return tuple(a + (b - a) * t for a, b in zip(rgb, other, strict=True))


class OrbView(NSView):
    """Paints a Look (state.py): halo, voice ripples, then the lit sphere. Our own design."""

    def initWithFrame_(self, frame):
        self = objc.super(OrbView, self).initWithFrame_(frame)
        if self is not None:
            self.look = None
        return self

    def isOpaque(self):
        return False

    def drawRect_(self, rect):
        look = self.look
        if look is None:
            return
        b = self.bounds()
        half = min(b.size.width, b.size.height) / 2
        cx, cy = b.size.width / 2, b.size.height / 2
        rgb = look.rgb
        # soft halo: the state colour fading to nothing
        a = look.halo_alpha  # a soft falloff: several stops, no visible edge
        halo = NSGradient.alloc().initWithColors_(
            [_colour(rgb, a), _colour(rgb, a * 0.6), _colour(rgb, a * 0.3), _colour(rgb, a * 0.1),
             _colour(rgb, 0.0)]
        )  # fmt: skip
        halo.drawInBezierPath_relativeCenterPosition_(_circle(cx, cy, look.halo * half),
                                                      NSZeroPoint)  # fmt: skip
        # ripples that follow the voice
        for ring in look.ripples:
            path = _circle(cx, cy, ring.radius * half)
            path.setLineWidth_(max(1.0, half / 40))
            _colour(_mix(rgb, (1, 1, 1), 0.25), ring.alpha).setStroke()
            path.stroke()
        # the sphere: lit from the top left, deeper colour at the rim
        r = look.core * half
        lit = _mix(rgb, (1, 1, 1), 0.35 + 0.45 * look.glow)
        deep = _mix(rgb, (0.02, 0.04, 0.08), 0.45 - 0.25 * look.glow)
        sphere = NSGradient.alloc().initWithColors_(
            [_colour(lit, 0.98), _colour(rgb, 0.95), _colour(deep, 0.95)]
        )
        sphere.drawInBezierPath_relativeCenterPosition_(_circle(cx, cy, r), NSMakePoint(-0.35, 0.4))
        rim = _circle(cx, cy, r)
        rim.setLineWidth_(max(0.8, half / 70))
        _colour(_mix(rgb, (1, 1, 1), 0.5), 0.25 + 0.3 * look.glow).setStroke()
        rim.stroke()


class TypePanel(NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def cancelOperation_(self, sender):  # Esc
        self.controller.closeBox()


class Controller(NSObject):
    """Owns the windows, the key tap and the 30 fps timer."""

    def initWithEngine_orb_size_(self, engine, orb, size):
        self = objc.super(Controller, self).init()
        if self is None:
            return None
        self.engine, self.orb = engine, orb
        self.size = SIZES.get(size, SIZES["default"])
        self.on_screen = None  # set by the CLI only when JARVIS_SCREEN_EXPLAIN=1
        self.animator = Animator()
        self.detector = g.GestureDetector()
        self.t0 = time.monotonic()
        self.previous_app = None
        self.tap = self.source = None
        return self

    # ---- setup -------------------------------------------------------------------------------

    @objc.python_method
    def start(self):
        self.makeOrb()
        self.makeBox()
        self.makeVisualPanel()
        self.installTap()
        timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1.0 / FPS, self, "tick:", None, True
        )
        NSRunLoop.currentRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)
        self.timer = timer

    @objc.python_method
    def makeOrb(self):
        vis = NSScreen.mainScreen().visibleFrame()
        x = vis.origin.x + vis.size.width - self.size - MARGIN
        y = vis.origin.y + MARGIN
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, self.size, self.size),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False,
        )  # fmt: skip
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(False)
        panel.setLevel_(NSStatusWindowLevel)
        panel.setIgnoresMouseEvents_(True)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary | NSWindowCollectionBehaviorIgnoresCycle
        )  # fmt: skip
        view = OrbView.alloc().initWithFrame_(NSMakeRect(0, 0, self.size, self.size))
        panel.setContentView_(view)
        panel.orderFrontRegardless()
        self.orbPanel, self.orbView = panel, view

    @objc.python_method
    def makeVisualPanel(self):
        from jarvis.companion.visual_view import VisualView

        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 420, 300),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False,
        )  # fmt: skip
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setLevel_(NSStatusWindowLevel)
        panel.setIgnoresMouseEvents_(True)  # clicks pass through, like the orb
        panel.setHasShadow_(True)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        view = VisualView.alloc().initWithFrame_(NSMakeRect(0, 0, 420, 300))
        panel.setContentView_(view)
        self.visualPanel, self.visualView, self.visualUntil = panel, view, 0.0

    @objc.python_method
    def showVisual(self, visual, seconds: float = 25.0):
        """Called from the worker thread: show a chart / timeline / to-do above the orb."""
        from jarvis.companion.visual_view import size_for

        def show():
            w, h = size_for(visual)
            vis = NSScreen.mainScreen().visibleFrame()
            x = vis.origin.x + vis.size.width - w - MARGIN
            y = vis.origin.y + MARGIN + self.size + 8
            self.visualPanel.setFrame_display_(NSMakeRect(x, y, w, h), False)
            self.visualView.setFrame_(NSMakeRect(0, 0, w, h))
            self.visualView.visual = visual
            self.visualView.setNeedsDisplay_(True)
            self.visualPanel.orderFrontRegardless()
            self.visualUntil = time.monotonic() + seconds

        AppHelper.callAfter(show)

    @objc.python_method
    def hideVisual(self):
        if getattr(self, "visualPanel", None) is not None:
            self.visualPanel.orderOut_(None)
            self.visualUntil = 0.0

    @objc.python_method
    def makeBox(self):
        vis = NSScreen.mainScreen().visibleFrame()
        w, h = 460, 64
        x = vis.origin.x + (vis.size.width - w) / 2
        y = vis.origin.y + vis.size.height * 0.62
        box = TypePanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, w, h), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered, False,
        )  # fmt: skip
        box.setTitle_("Ask Jarvis")
        box.setLevel_(NSStatusWindowLevel)
        box.setHidesOnDeactivate_(False)
        box.controller = self
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(12, 18, w - 24, 28))
        field.setFont_(NSFont.systemFontOfSize_(15))
        field.setPlaceholderString_("Type a question, Enter to send, Esc to close")
        field.setTarget_(self)
        field.setAction_("submit:")
        box.contentView().addSubview_(field)
        self.box, self.field = box, field

    @objc.python_method
    def installTap(self):
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged) | Quartz.CGEventMaskBit(
            Quartz.kCGEventKeyDown
        )
        tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly, mask, self._onEvent, None,
        )  # fmt: skip
        if tap is None:
            raise RuntimeError(
                "macOS refused the key listener. Allow this app in System Settings > Privacy & "
                "Security > Input Monitoring, then quit and reopen it."
            )
        source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
        Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetMain(), source, Quartz.kCFRunLoopCommonModes)
        Quartz.CGEventTapEnable(tap, True)
        self.tap, self.source = tap, source

    # ---- events ------------------------------------------------------------------------------

    @objc.python_method
    def _onEvent(self, proxy, etype, event, refcon):
        now = time.monotonic()
        if etype in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            Quartz.CGEventTapEnable(self.tap, True)  # macOS paused it; carry on
            return event
        if etype == Quartz.kCGEventFlagsChanged:
            f = Quartz.CGEventGetFlags(event)
            mods = g.Mods(
                ctrl=bool(f & Quartz.kCGEventFlagMaskControl),
                alt=bool(f & Quartz.kCGEventFlagMaskAlternate),
                cmd=bool(f & Quartz.kCGEventFlagMaskCommand),
                shift=bool(f & Quartz.kCGEventFlagMaskShift),
            )
            self.handle(self.detector.flags(mods, now))
        elif etype == Quartz.kCGEventKeyDown:
            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            self.handle(self.detector.key(now, escape=code == ESC_KEYCODE))
        return event  # listen-only: always passed through untouched

    @objc.python_method
    def handle(self, events):
        for e in events:
            if e in (g.TALK_START, g.TYPE_BOX, g.ESCAPE):
                self.hideVisual()  # a new question (or Esc) clears the last visual
            if e == g.TALK_START:
                self.engine.begin_listening()
            elif e == g.TALK_END:
                self.engine.end_listening()
            elif e == g.TALK_CANCEL:
                self.engine.cancel_listening()
            elif e == g.TYPE_BOX:
                self.openBox()
            elif e == g.ESCAPE:
                self.engine.stop_speaking()
            elif e == g.SCREEN and self.on_screen is not None:
                self.on_screen()

    def tick_(self, timer):
        now = time.monotonic()
        self.handle(self.detector.tick(now))
        if getattr(self, "visualUntil", 0.0) and now > self.visualUntil:
            self.hideVisual()
        state, level = self.orb.step(now)
        self.orbView.look = self.animator.frame(state, level, now - self.t0)
        self.orbView.setNeedsDisplay_(True)

    # ---- typed box ---------------------------------------------------------------------------

    @objc.python_method
    def activate(self):
        app = NSApplication.sharedApplication()
        if hasattr(app, "activate"):
            app.activate()
        else:
            app.activateIgnoringOtherApps_(True)

    @objc.python_method
    def openBox(self):
        self.previous_app = NSWorkspace.sharedWorkspace().frontmostApplication()
        self.field.setStringValue_("")
        self.activate()
        self.box.makeKeyAndOrderFront_(None)
        self.box.makeFirstResponder_(self.field)

    @objc.python_method
    def closeBox(self):
        self.box.orderOut_(None)
        if self.previous_app is not None:
            self.previous_app.activateWithOptions_(0)  # give focus back
            self.previous_app = None

    def submit_(self, sender):
        text = str(self.field.stringValue() or "")
        self.closeBox()
        self.engine.submit_text(text)

    # ---- confirm dialogs (called from the worker thread) ---------------------------------------

    @objc.python_method
    def confirm_image(self, png: bytes, timeout: float = 180.0) -> bool:
        """Show exactly this screenshot and ask before it goes to the local model."""
        done, answer = threading.Event(), [False]

        def ask():
            try:
                self.activate()
                answer[0] = ask_image(png)
            finally:
                done.set()

        AppHelper.callAfter(ask)
        return done.wait(timeout) and answer[0]

    @objc.python_method
    def confirm(self, message: str, timeout: float = 120.0) -> bool:
        done, answer = threading.Event(), [False]

        def ask():
            try:
                self.activate()
                alert = NSAlert.alloc().init()
                alert.setMessageText_("Jarvis wants to save something")
                alert.setInformativeText_(message)
                alert.addButtonWithTitle_("Save")
                alert.addButtonWithTitle_("Don't save")
                answer[0] = alert.runModal() == NSAlertFirstButtonReturn
            finally:
                done.set()

        AppHelper.callAfter(ask)
        return done.wait(timeout) and answer[0]


def ask_image(png: bytes) -> bool:
    """A modal dialog with a preview of the screenshot: Send to local model / Cancel."""
    from AppKit import NSData, NSImage, NSImageView

    alert = NSAlert.alloc().init()
    alert.setMessageText_("Send this screenshot to the local model?")
    alert.setInformativeText_("Only this image, only to the model on this Mac. It isn't saved. "
                              "Nothing is sent to Gemini.")  # fmt: skip
    alert.addButtonWithTitle_("Cancel")  # first = default: Return never sends by accident
    alert.addButtonWithTitle_("Send to local model")
    image = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png, len(png)))
    if image is not None:
        size = image.size()
        scale = min(1.0, 460 / max(1.0, size.width), 300 / max(1.0, size.height))
        view = NSImageView.alloc().initWithFrame_(
            NSMakeRect(0, 0, size.width * scale, size.height * scale))  # fmt: skip
        view.setImage_(image)
        alert.setAccessoryView_(view)
    return alert.runModal() == NSAlertFirstButtonReturn + 1


def make_controller(engine, orb, size: str = "default") -> Controller:
    """The controller without starting the event loop (wiring the confirm callback first)."""
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    return Controller.alloc().initWithEngine_orb_size_(engine, orb, size)


def run_controller(controller: Controller) -> None:
    controller.start()
    AppHelper.runEventLoop(installInterrupt=True)
