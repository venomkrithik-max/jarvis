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
)
from Foundation import NSObject
from PyObjCTools import AppHelper

from jarvis.companion import gestures as g
from jarvis.companion.state import COLOURS, core_scale, rings

ORB_SIZE = 110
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


class OrbView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(OrbView, self).initWithFrame_(frame)
        if self is not None:
            self.frame_state = ("idle", 0.0, 0.0)  # (state, level, t)
        return self

    def isOpaque(self):
        return False

    def drawRect_(self, rect):
        state, level, t = self.frame_state
        b = self.bounds()
        cx, cy = b.size.width / 2, b.size.height / 2
        base = min(b.size.width, b.size.height) * 0.2
        rgb = COLOURS[state]
        for ring in rings(state, level, t, base):
            r = ring.radius
            path = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))
            path.setLineWidth_(2.0)
            _colour(rgb, ring.alpha).setStroke()
            path.stroke()
        r = base * core_scale(state, level)
        alpha = 0.55 if state == "idle" else 0.9
        _colour(rgb, alpha).setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r)).fill()
        h = r * 0.45  # a soft highlight, our own simple look
        _colour((1, 1, 1), 0.22).setFill()
        NSBezierPath.bezierPathWithOvalInRect_(
            NSMakeRect(cx - h * 0.9, cy + r * 0.15, h * 1.2, h * 0.8)
        ).fill()


class TypePanel(NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def cancelOperation_(self, sender):  # Esc
        self.controller.closeBox()


class Controller(NSObject):
    """Owns the windows, the key tap and the 30 fps timer."""

    def initWithEngine_orb_(self, engine, orb):
        self = objc.super(Controller, self).init()
        if self is None:
            return None
        self.engine, self.orb = engine, orb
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
        self.installTap()
        timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            1.0 / FPS, self, "tick:", None, True
        )
        NSRunLoop.currentRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)
        self.timer = timer

    @objc.python_method
    def makeOrb(self):
        vis = NSScreen.mainScreen().visibleFrame()
        x = vis.origin.x + vis.size.width - ORB_SIZE - MARGIN
        y = vis.origin.y + MARGIN
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, ORB_SIZE, ORB_SIZE),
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
        view = OrbView.alloc().initWithFrame_(NSMakeRect(0, 0, ORB_SIZE, ORB_SIZE))
        panel.setContentView_(view)
        panel.orderFrontRegardless()
        self.orbPanel, self.orbView = panel, view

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

    def tick_(self, timer):
        now = time.monotonic()
        self.handle(self.detector.tick(now))
        state, level = self.orb.step(now)
        self.orbView.frame_state = (state, level, now - self.t0)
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


def make_controller(engine, orb) -> Controller:
    """The controller without starting the event loop (wiring the confirm callback first)."""
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    return Controller.alloc().initWithEngine_orb_(engine, orb)


def run_controller(controller: Controller) -> None:
    controller.start()
    AppHelper.runEventLoop(installInterrupt=True)
