"""Linux (Wayland/KDE + Sober) backend: portal screencast + uinput keyboard + KWin focus."""
from __future__ import annotations

import numpy as np

from .capture import ScreenCapture
from .control import Keyboard, sober_window_state


class LinuxBackend:
    def __init__(self, height: int = 720, fps: int = 10, source: str = "window"):
        self.cap = ScreenCapture(height=height, fps=fps, source=source)
        self.kb = Keyboard()
        # A window screencast includes the server-side title bar; the bot crops it.
        self.includes_titlebar = source == "window"

    def grab(self, timeout: float = 2.0) -> np.ndarray | None:
        return self.cap.grab(timeout)

    def grab_fresh(self, timeout: float = 2.0) -> np.ndarray | None:
        return self.cap.grab_fresh(timeout)

    def set_keys(self, keys: set[str]) -> None:
        self.kb.set_keys(keys)

    def release_all(self) -> None:
        self.kb.release_all()

    def is_focused(self) -> bool:
        st = sober_window_state(activate=False)
        return bool(st.get("ok") and st.get("active"))

    def focus(self) -> bool:
        st = sober_window_state(activate=True)
        return bool(st.get("ok") and st.get("active"))

    def hotkey_toggled(self) -> bool:
        return False  # no global hotkeys on Wayland; switching windows pauses instead

    def close(self) -> None:
        try:
            self.kb.close()
        finally:
            self.cap.close()
