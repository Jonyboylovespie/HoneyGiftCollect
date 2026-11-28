"""Windows diagnostics, run inside the bot's session: Roblox client size/DPI and a desktop screenshot."""
import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgc.windows_backend import find_roblox_windows, user32  # sets DPI awareness on import

import cv2
import mss
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\HoneyGiftCollect\logs")
wins = find_roblox_windows()
print("roblox windows:", wins)
for h in wins:
    r = wintypes.RECT(); user32.GetClientRect(h, ctypes.byref(r))
    wr = wintypes.RECT(); user32.GetWindowRect(h, ctypes.byref(wr))
    p = wintypes.POINT(0, 0); user32.ClientToScreen(h, ctypes.byref(p))
    try:
        dpi = ctypes.WinDLL("user32").GetDpiForWindow(h)
    except Exception as e:  # pragma: no cover
        dpi = f"n/a ({e})"
    print(f"hwnd={h} client={r.right - r.left}x{r.bottom - r.top} client_origin=({p.x},{p.y}) "
          f"window_rect=({wr.left},{wr.top},{wr.right},{wr.bottom}) dpi={dpi} "
          f"iconic={bool(user32.IsIconic(h))} foreground={user32.GetForegroundWindow() == h}")
with mss.mss() as sct:
    for i, m in enumerate(sct.monitors):
        print(f"monitor[{i}] = {m}")
    shot = np.asarray(sct.grab(sct.monitors[0]))[:, :, :3]
    path = out / "desktop.png"
    cv2.imwrite(str(path), shot)
    print("desktop screenshot:", path, shot.shape)
