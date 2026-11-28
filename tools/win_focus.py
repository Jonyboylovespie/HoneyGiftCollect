"""Restore + maximize (or fullscreen-sized) the Roblox window and bring it to the foreground.

usage: win_focus.py [maximize|restore]
"""
import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgc.windows_backend import find_roblox_windows, user32

SW_RESTORE, SW_MAXIMIZE = 9, 3
VK_MENU, KEYEVENTF_KEYUP = 0x12, 0x0002

mode = sys.argv[1] if len(sys.argv) > 1 else "maximize"
wins = find_roblox_windows()
if not wins:
    print("no Roblox window found")
    raise SystemExit(1)
h = wins[0]
user32.ShowWindow(h, SW_RESTORE)
time.sleep(0.5)
if mode == "maximize":
    user32.ShowWindow(h, SW_MAXIMIZE)
    time.sleep(0.5)
# A tapped Alt key lets this process take the foreground (SetForegroundWindow lock rule).
user32.keybd_event(VK_MENU, 0, 0, 0)
user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
user32.BringWindowToTop(h)
ok = user32.SetForegroundWindow(h)
time.sleep(0.5)
r = wintypes.RECT(); user32.GetClientRect(h, ctypes.byref(r))
print(f"SetForegroundWindow={ok} foreground={user32.GetForegroundWindow() == h} "
      f"iconic={bool(user32.IsIconic(h))} zoomed={bool(user32.IsZoomed(h))} client={r.right}x{r.bottom}")
