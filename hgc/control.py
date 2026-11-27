"""Keyboard input (uinput virtual keyboard) and window focus helpers for KDE Wayland."""
from __future__ import annotations

import os
import tempfile
import time

import dbus
from evdev import UInput, ecodes as e

KEYS = {
    "w": e.KEY_W,
    "a": e.KEY_A,
    "s": e.KEY_S,
    "d": e.KEY_D,
    "space": e.KEY_SPACE,
}


class Keyboard:
    """Virtual keyboard. Only the four movement keys (+space) are ever pressed."""

    def __init__(self) -> None:
        self.ui = UInput({e.EV_KEY: list(KEYS.values())}, name="honeygiftcollect-kbd")
        self.down: set[str] = set()
        time.sleep(0.3)  # let the compositor pick up the new device

    def set_keys(self, keys: set[str]) -> None:
        """Make exactly `keys` held down (release others)."""
        changed = False
        for k in self.down - keys:
            self.ui.write(e.EV_KEY, KEYS[k], 0)
            changed = True
        for k in keys - self.down:
            self.ui.write(e.EV_KEY, KEYS[k], 1)
            changed = True
        if changed:
            self.ui.syn()
        self.down = set(keys)

    def tap(self, key: str, hold: float = 0.05) -> None:
        self.ui.write(e.EV_KEY, KEYS[key], 1)
        self.ui.syn()
        time.sleep(hold)
        self.ui.write(e.EV_KEY, KEYS[key], 0)
        self.ui.syn()

    def release_all(self) -> None:
        self.set_keys(set())

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.ui.close()


_KWIN_SCRIPT = """
const wins = workspace.windowList();
let found = null;
for (const w of wins) {
    if (%(match)s) { found = w; break; }
}
if (found) {
    if (%(activate)s) { workspace.activeWindow = found; }
    callDBus("%(bus)s", "/", "org.hgc.Reply", "reply",
             JSON.stringify({ok: true, active: workspace.activeWindow === found,
                             caption: found.caption}));
} else {
    callDBus("%(bus)s", "/", "org.hgc.Reply", "reply", JSON.stringify({ok: false}));
}
"""

SOBER_MATCH = (
    'w.resourceClass.toLowerCase().indexOf("sober") >= 0 || '
    'w.resourceName.toLowerCase().indexOf("sober") >= 0 || w.caption === "Sober"'
)


def _run_kwin_script(source: str) -> None:
    bus = dbus.SessionBus()
    scripting = dbus.Interface(bus.get_object("org.kde.KWin", "/Scripting"), "org.kde.kwin.Scripting")
    fd, path = tempfile.mkstemp(suffix=".js", prefix="hgc_")
    with os.fdopen(fd, "w") as f:
        f.write(source)
    name = os.path.basename(path)
    try:
        sid = int(scripting.loadScript(path, name, signature="ss"))
        script = bus.get_object("org.kde.KWin", f"/Scripting/Script{sid}")
        try:
            dbus.Interface(script, "org.kde.kwin.Script").run()
        except dbus.DBusException:
            dbus.Interface(bus.get_object("org.kde.KWin", f"/{sid}"), "org.kde.kwin.Script").run()
    finally:
        try:
            scripting.unloadScript(name, signature="s")
        except dbus.DBusException:
            pass
        os.unlink(path)


def sober_window_state(activate: bool = False, timeout: float = 2.0) -> dict:
    """Ask KWin about the Sober window (and optionally focus it).

    Returns e.g. {"ok": True, "active": True, "caption": "Sober"}.
    """
    import json

    import dbus.service
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib

    DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    result: dict = {}
    loop = GLib.MainLoop()

    class Reply(dbus.service.Object):
        @dbus.service.method("org.hgc.Reply", in_signature="s", out_signature="")
        def reply(self, payload):
            result.update(json.loads(str(payload)))
            loop.quit()

    obj = Reply(bus, "/")
    try:
        _run_kwin_script(
            _KWIN_SCRIPT
            % {
                "match": SOBER_MATCH,
                "activate": "true" if activate else "false",
                "bus": bus.get_unique_name(),
            }
        )
        GLib.timeout_add(int(timeout * 1000), loop.quit)
        loop.run()
    finally:
        obj.remove_from_connection()
    return result


if __name__ == "__main__":
    print(sober_window_state(activate=False))
