"""Windows backend: capture the Roblox window with mss, move with SendInput scancodes.

Pure ctypes + mss, no pywin32. Roblox reads keyboard scancodes, so keys are sent with
KEYEVENTF_SCANCODE (virtual-key-only events are ignored by the game).
"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import cv2
import mss
import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)

try:  # Per-monitor DPI awareness so window rects are in real pixels.
    ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
except Exception:  # pragma: no cover - older Windows
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
SCANCODES = {"w": 0x11, "a": 0x1E, "s": 0x1F, "d": 0x20, "space": 0x39}
VK_F8 = 0x77

ULONG_PTR = ctypes.c_size_t


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
user32.IsWindowVisible.argtypes = (wintypes.HWND,)
user32.IsIconic.argtypes = (wintypes.HWND,)
user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
user32.GetAsyncKeyState.restype = ctypes.c_short
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _title(hwnd) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def find_roblox_windows(title: str = "Roblox") -> list[int]:
    found: list[int] = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and _title(hwnd) == title:
            found.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return found


class WindowsBackend:
    def __init__(self, height: int = 720, fps: int = 10, window_index: int = 0, title: str = "Roblox"):
        wins = find_roblox_windows(title)
        if not wins:
            raise RuntimeError(f'No visible window titled "{title}" found. Is Roblox open?')
        if window_index >= len(wins):
            raise RuntimeError(f"Only {len(wins)} Roblox window(s) found")
        self.hwnd = wins[window_index]
        self.height = height
        self.period = 1.0 / fps
        self._last = 0.0
        self.sct = mss.mss()
        self.down: set[str] = set()
        self.includes_titlebar = False  # we capture the client area only
        self._f8_prev = False
        self.paused_by_hotkey = False

    # ---- capture -------------------------------------------------------
    def _client_rect(self):
        r = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(r))
        p = wintypes.POINT(0, 0)
        user32.ClientToScreen(self.hwnd, ctypes.byref(p))
        return p.x, p.y, r.right - r.left, r.bottom - r.top

    def grab(self, timeout: float = 2.0) -> np.ndarray | None:
        wait = self._last + self.period - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        if user32.IsIconic(self.hwnd):
            return None
        x, y, w, h = self._client_rect()
        if w < 50 or h < 50:
            return None
        shot = self.sct.grab({"left": x, "top": y, "width": w, "height": h})
        img = np.ascontiguousarray(np.asarray(shot)[:, :, :3])  # BGRA -> BGR
        if h != self.height:
            nw = int(round(w * self.height / h))
            img = cv2.resize(img, (nw, self.height), interpolation=cv2.INTER_AREA)
        return img

    def grab_fresh(self, timeout: float = 2.0) -> np.ndarray | None:
        self._last = 0.0
        return self.grab(timeout)

    # ---- keyboard ------------------------------------------------------
    def _send(self, key: str, up: bool) -> None:
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0)
        inp = INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=KEYBDINPUT(0, SCANCODES[key], flags, 0, 0)))
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def set_keys(self, keys: set[str]) -> None:
        for k in self.down - keys:
            self._send(k, True)
        for k in keys - self.down:
            self._send(k, False)
        self.down = set(keys)

    def release_all(self) -> None:
        self.set_keys(set())

    # ---- window state --------------------------------------------------
    def is_focused(self) -> bool:
        return user32.GetForegroundWindow() == self.hwnd

    def focus(self) -> bool:
        user32.SetForegroundWindow(self.hwnd)
        time.sleep(0.2)
        return self.is_focused()

    def hotkey_toggled(self) -> bool:
        """True once each time F8 is pressed (pause/resume)."""
        down = bool(user32.GetAsyncKeyState(VK_F8) & 0x8000)
        fired = down and not self._f8_prev
        self._f8_prev = down
        return fired

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.sct.close()
