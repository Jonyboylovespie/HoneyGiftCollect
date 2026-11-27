"""Low-overhead screen capture on Wayland via xdg-desktop-portal ScreenCast + PipeWire.

The portal asks once for permission (pick the game window or monitor); the grant is
persisted with a restore token so later runs start without a dialog.

Frames are rate-limited and downscaled inside GStreamer before they reach Python,
so per-frame cost is a small BGR numpy array.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import dbus
import numpy as np
from dbus.mainloop.glib import DBusGMainLoop

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SC_IFACE = "org.freedesktop.portal.ScreenCast"
REQ_IFACE = "org.freedesktop.portal.Request"

SOURCE_MONITOR = 1
SOURCE_WINDOW = 2


class PortalError(RuntimeError):
    pass


def _token_file(name: str) -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "honeygiftcollect"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"restore_token_{name}"


class _Portal:
    """Minimal synchronous wrapper around the async Request/Response portal pattern."""

    def __init__(self) -> None:
        DBusGMainLoop(set_as_default=True)
        self.bus = dbus.SessionBus()
        self.sc = dbus.Interface(self.bus.get_object(PORTAL_BUS, PORTAL_PATH), SC_IFACE)
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")
        self._n = 0

    def _call(self, method, *args, options: dict, timeout: float = 120.0):
        self._n += 1
        token = f"hgc{os.getpid()}_{self._n}"
        options = dict(options)
        options["handle_token"] = token
        req_path = f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        loop = GLib.MainLoop()
        result: dict = {}

        def on_response(code, results):
            result["code"] = int(code)
            result["results"] = results
            loop.quit()

        match = self.bus.add_signal_receiver(
            on_response, "Response", REQ_IFACE, PORTAL_BUS, req_path
        )
        try:
            method(*args, options)
            GLib.timeout_add(int(timeout * 1000), loop.quit)
            loop.run()
        finally:
            match.remove()
        if "code" not in result:
            raise PortalError(f"portal request timed out ({method._method_name})")
        if result["code"] != 0:
            raise PortalError(
                f"portal request {method._method_name} was "
                + ("cancelled by the user" if result["code"] == 1 else "denied/failed")
            )
        return result["results"]

    def start(self, source_types: int, persist_name: str):
        res = self._call(
            self.sc.CreateSession,
            options={"session_handle_token": f"hgcs{os.getpid()}"},
        )
        session = res["session_handle"]
        sel = {
            "types": dbus.UInt32(source_types),
            "multiple": False,
            "cursor_mode": dbus.UInt32(1),  # hidden
            "persist_mode": dbus.UInt32(2),  # persist until revoked
        }
        tf = _token_file(persist_name)
        if tf.exists():
            sel["restore_token"] = tf.read_text().strip()
        self._call(self.sc.SelectSources, dbus.ObjectPath(session), options=sel)
        res = self._call(self.sc.Start, dbus.ObjectPath(session), "", options={}, timeout=600)
        if "restore_token" in res:
            tf.write_text(str(res["restore_token"]))
        streams = res["streams"]
        if not streams:
            raise PortalError("no stream was shared")
        node_id = int(streams[0][0])
        props = streams[0][1]
        fd = self.sc.OpenPipeWireRemote(dbus.ObjectPath(session), {})
        return session, node_id, fd.take(), props


class ScreenCapture:
    """Delivers the most recent frame as a BGR uint8 array of shape (height, width, 3)."""

    def __init__(
        self,
        height: int = 720,
        fps: int = 10,
        source: str = "window",
        persist_name: str = "default",
    ) -> None:
        Gst.init(None)
        self.height = height
        types = SOURCE_WINDOW if source == "window" else SOURCE_MONITOR
        self.portal = _Portal()
        self.session, self._node, self._fd, _props = self.portal.start(types, persist_name)
        self.fps = fps
        self.pipeline = None
        self._native: tuple[int, int] | None = None
        self._next_size_check = 0.0
        self._build(16 * height // 9, height)  # placeholder size until the source size is known
        self._wait_native()

    def _build(self, width: int, height: int) -> None:
        """(Re)build the pipeline with an explicit output size.

        Changing caps on a running pipeline makes pipewiresrc renegotiate and stall for
        seconds at a time, so a size change rebuilds the pipeline instead (cheap, rare).
        """
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
        fd = os.dup(self._fd)  # pipewiresrc closes its fd when torn down
        desc = (
            f"pipewiresrc name=src fd={fd} path={self._node} do-timestamp=true keepalive-time=1000 "
            f"always-copy=false ! "
            f"video/x-raw,max-framerate={self.fps}/1 ! "
            f"videorate drop-only=true max-rate={self.fps} ! "
            f"videoconvert n-threads=1 ! videoscale method=bilinear n-threads=1 ! "
            f"video/x-raw,format=BGR,width={width},height={height},pixel-aspect-ratio=1/1 ! "
            f"appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false"
        )
        self.pipeline = Gst.parse_launch(desc)
        self.sink = self.pipeline.get_by_name("sink")
        self._src_pad = self.pipeline.get_by_name("src").get_static_pad("src")
        self.pipeline.set_state(Gst.State.PLAYING)

    def _source_size(self) -> tuple[int, int] | None:
        caps = self._src_pad.get_current_caps()
        if caps is None:
            return None
        st = caps.get_structure(0)
        ok_w, sw = st.get_int("width")
        ok_h, sh = st.get_int("height")
        return (sw, sh) if ok_w and ok_h and sh > 0 else None

    def _wait_native(self, timeout: float = 5.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            self.sink.emit("try-pull-sample", int(0.2 * Gst.SECOND))
            if self._source_size():
                self._next_size_check = 0.0
                self._check_size()
                return

    def _check_size(self) -> None:
        """Keep the output `height` px tall with the source's aspect ratio."""
        now = time.monotonic()
        if now < self._next_size_check:
            return
        self._next_size_check = now + 2.0
        size = self._source_size()
        if size is None or size == self._native:
            return
        self._native = size
        sw, sh = size
        h = min(self.height, sh)
        w = max(2, int(round(sw * h / sh / 2)) * 2)
        self._build(w, h)

    def grab(self, timeout: float = 2.0) -> np.ndarray | None:
        self._check_size()
        sample = self.sink.emit("try-pull-sample", int(timeout * Gst.SECOND))
        if sample is None:
            return None
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            stride = len(info.data) // h
            arr = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, : w * 3]
            return arr.reshape(h, w, 3).copy()
        finally:
            buf.unmap(info)

    def grab_fresh(self, timeout: float = 2.0) -> np.ndarray | None:
        """Drop the buffered (possibly stale) frame and wait for the next one."""
        self.sink.emit("try-pull-sample", 0)
        return self.grab(timeout)

    def close(self) -> None:
        self.pipeline.set_state(Gst.State.NULL)
        os.close(self._fd)


if __name__ == "__main__":
    import sys

    import cv2

    cap = ScreenCapture(source=sys.argv[1] if len(sys.argv) > 1 else "window")
    t0 = time.time()
    n = 0
    frame = None
    while time.time() - t0 < 5:
        f = cap.grab()
        if f is not None:
            frame = f
            n += 1
    print(f"{n} frames in 5s")
    if frame is not None:
        cv2.imwrite("/tmp/hgc_capture_test.png", frame)
    cap.close()
