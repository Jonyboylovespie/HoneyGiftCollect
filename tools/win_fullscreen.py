"""Focus Roblox and toggle its own fullscreen (F11) if the client area isn't the full screen yet."""
import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgc.windows_backend import INPUT, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, _INPUTUNION
from hgc.windows_backend import find_roblox_windows, user32

SW_RESTORE, VK_MENU = 9, 0x12


def client(h):
    r = wintypes.RECT(); user32.GetClientRect(h, ctypes.byref(r))
    p = wintypes.POINT(0, 0); user32.ClientToScreen(h, ctypes.byref(p))
    return p.x, p.y, r.right, r.bottom


def key(scan):
    for flags in (KEYEVENTF_SCANCODE, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP):
        inp = INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=KEYBDINPUT(0, scan, flags, 0, 0)))
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        time.sleep(0.05)


h = find_roblox_windows()[0]
sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
if user32.IsIconic(h):
    user32.ShowWindow(h, SW_RESTORE); time.sleep(0.5)
user32.keybd_event(VK_MENU, 0, 0, 0); user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
user32.SetForegroundWindow(h); time.sleep(0.5)
print("before:", client(h), "screen", sw, sh, "foreground", user32.GetForegroundWindow() == h)
if client(h)[2:] != (sw, sh) and user32.GetForegroundWindow() == h:
    key(0x57)  # F11 = Roblox fullscreen toggle
    time.sleep(2.0)
print("after:", client(h), "foreground", user32.GetForegroundWindow() == h)
