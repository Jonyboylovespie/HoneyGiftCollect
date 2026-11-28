"""Honey-token bot: find honey tokens, walk onto them, don't miss any.

Reuses hgc's capture, movement, calibration and odometry. Targets = candidates that pass the honey
classifier for `min_hits` frames, anywhere on screen except the exact HUD pixel mask. After arriving,
if the coin is still next to the character it steps onto it again (up to MAX_RETRIES).
"""
from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np

from hgc.bot import Bot, BotConfig
from hgc.detect import DetectorConfig, draw

from .hudmask import load as load_hud

MAX_RETRIES = 3      # extra steps onto a coin that is still there after arriving
NEAR_PLAYER = 0.12   # (frame heights) a coin this close after arriving = not touched yet
OVERSHOOT_PX = 10.0  # walk slightly past the coin centre so the character touches it
STUCK_IGNORE_S = 20.0  # a spot that can't be collected after all retries is skipped this long
DET_CFG = dict(min_solidity=0.0, max_clutter=1.0, ignore_top=0.0, ignore_bottom=0.0, player_radius=0.03,
               min_len=0.018, min_aspect=1.2, min_fill=0.35)


class HoneyBot(Bot):
    def __init__(self, backend, cfg: BotConfig, classifier):
        super().__init__(backend, cfg, det_cfg=DetectorConfig(**DET_CFG), classifier=classifier)
        self.hud_mask = load_hud()
        self.stats.update({"walks": 0, "retries": 0, "stuck": 0})

    pos_log: str | None = None  # test aid: append "time x y" of the character after every move

    def move(self, dx: float, dy: float, max_t: float):
        out = super().move(dx, dy, max_t)
        if self.pos_log:
            with open(self.pos_log, "a") as f:
                f.write(f"{time.time():.3f} {self.pos[0]:.1f} {self.pos[1]:.1f}\n")
        return out

    def observe(self, fresh: bool = False):
        frame = self.be.grab_fresh() if fresh else self.be.grab()
        if frame is None:
            return None, None, []
        vp = self.viewport(frame)
        c = self.center(vp)
        self.stats["frames"] += 1
        dets = [d for d in self.det.detect(vp, c) if not self._is_hud(d.x, d.y)]
        self.stats["visible"] += len(dets)
        return vp, c, dets

    def _is_hud(self, x: float, y: float) -> bool:
        m = self.hud_mask
        return m is not None and 0 <= int(y) < m.shape[0] and 0 <= int(x) < m.shape[1] and bool(m[int(y), int(x)])

    def _coin_next_to_player(self, frames: int = 4):
        """Spinning coins are invisible edge-on in some frames, so look a few times."""
        r = NEAR_PLAYER * self.cfg.height
        for i in range(frames):
            vp, c, dets = self.observe(fresh=(i == 0))
            if vp is None:
                continue
            self.tracker.update(dets)
            self.last_dets = dets
            near = [d for d in dets if math.hypot(d.x - c[0], d.y - c[1]) < r]
            if near:
                return min(near, key=lambda d: math.hypot(d.x - c[0], d.y - c[1])), c
        return None, None

    def pick_target(self, c, now: float):
        h = self.cfg.height
        self.blacklist = [b for b in self.blacklist if b[2] > now]
        best, best_d = None, float("inf")
        for t in self.tracker.confirmed(self.cfg.min_hits):
            wp = self.world(t.x, t.y, c)
            if np.linalg.norm(wp) > self.cfg.leash * h:
                continue
            if any(math.hypot(wp[0] - bx, wp[1] - by) < 0.05 * h for bx, by, _ in self.blacklist):
                continue
            d = math.hypot(t.x - c[0], t.y - c[1])
            if d < best_d:
                best, best_d = t, d
        return best

    def _step_onto(self, dx: float, dy: float):
        d = math.hypot(dx, dy)
        if 0 < d < self.speed_px * self.cfg.max_segment:  # final approach: slight overshoot
            k = (d + OVERSHOOT_PX) / d
            dx, dy = dx * k, dy * k
        return self.move(dx, dy, self.cfg.max_segment)

    def run(self) -> None:
        cfg = self.cfg
        if not self.be.focus():
            self.log("could not focus the game window automatically")
        self.wait_for_focus()
        self.calibrate()
        start = last_focus_check = last_report = time.time()
        paused = False
        vp, c, dets = self.observe()
        self.tracker.update(dets)
        self.last_dets = dets
        while cfg.duration is None or time.time() - start < cfg.duration:
            now = time.time()
            if self.be.hotkey_toggled():
                paused = not paused
                self.be.release_all()
                self.log("paused (F8 to resume)" if paused else "resumed")
            if paused:
                time.sleep(0.1)
                continue
            if now - last_focus_check > 1.0:
                last_focus_check = now
                self.wait_for_focus()
            if now - last_report > 30:
                last_report = now
                self.report()

            target = self.pick_target(c, now) if vp is not None else None
            self._debug(vp, c, dets, target)
            if target is not None:
                wp = self.world(target.x, target.y, c)
                reached, vp, c, dets = self._step_onto(target.x - c[0], target.y - c[1])
                if reached and vp is not None:
                    self.stats["walks"] += 1
                    for _ in range(MAX_RETRIES):
                        d, cc = self._coin_next_to_player()
                        if d is None:
                            break
                        self.stats["retries"] += 1
                        reached, vp, c, dets = self._step_onto(d.x - cc[0], d.y - cc[1])
                    else:
                        d, _ = self._coin_next_to_player()
                        if d is not None:
                            self.stats["stuck"] += 1
                            self.blacklist.append((wp[0], wp[1], time.time() + STUCK_IGNORE_S))
                    self.tracker.tracks = [t for t in self.tracker.tracks
                                           if math.hypot(*(self.world(t.x, t.y, c) - wp)) > 0.04 * cfg.height]
                    vp, c, dets = self.observe()
                    self.tracker.update(dets)
                    self.last_dets = dets
                continue
            home = -self.pos
            if np.linalg.norm(home) > 0.25 * cfg.leash * cfg.height:
                _, vp, c, dets = self.move(home[0], home[1], cfg.max_segment)
                continue
            vp, c, dets = self.observe()
            self.tracker.update(dets)
            self.last_dets = dets
        self.report()

    def report(self) -> None:
        s = self.stats
        self.log(f"walks to honey tokens: {s['walks']}  extra steps: {s['retries']}  "
                 f"uncollectable spots skipped: {s['stuck']}  speed {self.speed_px:.0f}px/s  "
                 f"offset ({self.pos[0]:.0f},{self.pos[1]:.0f})")

    def _debug(self, vp, c, dets, target) -> None:
        if vp is None or not self.cfg.debug_dir:
            return
        self._iter += 1
        if self._iter % self.cfg.debug_every:
            return
        img = draw(vp, dets, c, self.tracker.confirmed(self.cfg.min_hits))
        if target is not None:
            cv2.line(img, (int(c[0]), int(c[1])), (int(target.x), int(target.y)), (255, 255, 0), 2)
        cv2.imwrite(os.path.join(self.cfg.debug_dir, f"{self._iter:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
