"""Record the Roblox window at a fixed rate for a while (independent of the bot), as JPGs.

usage: record.py SECONDS OUT_DIR [FPS]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from hgc.windows_backend import WindowsBackend

secs, out = float(sys.argv[1]), Path(sys.argv[2])
fps = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
out.mkdir(parents=True, exist_ok=True)
be = WindowsBackend(height=720, fps=fps)
t0 = time.time()
n = 0
while time.time() - t0 < secs:
    f = be.grab()
    if f is None:
        continue
    cv2.imwrite(str(out / f"{time.time():.3f}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
    n += 1
be.close()
print(f"recorded {n} frames in {secs:.0f}s -> {out}")
