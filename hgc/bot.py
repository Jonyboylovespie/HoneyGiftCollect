"""Token-collecting bot loop (platform independent).

Loop: grab a downscaled frame -> detect token candidates -> track them across frames ->
walk to the best confirmed one with precisely-timed WASD presses -> repeat.

The camera is top-down and follows the player, so a static token moves on screen by
exactly minus the player's movement. That lets the bot:
  * keep tracks alive while walking (shift tracks by the predicted movement),
  * measure its real walking speed from how far static tokens shifted (auto-calibration),
  * dead-reckon its position so it never wanders further than `leash` from where it started.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import DetectorConfig, Detection, TokenDetector, TokenTracker, draw

# Screen direction of each key with the default top-down camera (x right, y down).
KEY_DIRS = {"w": (0.0, -1.0), "s": (0.0, 1.0), "a": (-1.0, 0.0), "d": (1.0, 0.0)}


@dataclass
class BotConfig:
    height: int = 720
    fps: int = 10
    # Walking speed in frame-heights per second. None = auto-calibrate at start.
    speed: float | None = None
    # Max distance from the start point (frame-heights) the bot may walk.
    leash: float = 0.55
    # Longest single key press before re-checking the screen (seconds).
    max_segment: float = 0.45
    # Priority multipliers per rim colour; higher = preferred (cost = distance / weight).
    priority: dict[str, float] = field(default_factory=lambda: {"gold": 3.0})
    min_hits: int = 3
    # Player position = viewport centre + offset (fractions of frame height).
    player_offset: tuple[float, float] = (0.0, 0.0)
    dry_run: bool = False
    debug_dir: str | None = None
    debug_every: int = 5
    record_dir: str | None = None  # save raw (unannotated) frames for training
    duration: float | None = None
    verbose: bool = True
    # Override the detector's UI bands (fractions of frame height), None = default.
    ignore_top: float | None = None
    ignore_bottom: float | None = None


def measure_shift(before: np.ndarray, after: np.ndarray, expected, tol: float, min_inliers: int = 2):
    """How far the static scene moved on screen between two observations.

    `before` should be confirmed (static) token positions. Each is matched to the
    detection nearest its predicted new position (before + expected), within `tol`.
    The matches' displacements must agree (within 8 px of their median); returns
    (shift, inliers) or (None, n) when there isn't enough agreement.
    """
    if len(before) == 0 or len(after) == 0:
        return None, 0
    ex = np.asarray(expected, float)
    ds = []
    for p in before:
        dist = np.hypot(*(after - (p + ex)).T)
        j = int(np.argmin(dist))
        if dist[j] < tol:
            ds.append(after[j] - p)
    if len(ds) < min_inliers:
        return None, len(ds)
    ds = np.array(ds)
    med = np.median(ds, axis=0)
    inl = ds[np.hypot(*(ds - med).T) < 8.0]
    if len(inl) < min_inliers:
        return None, len(inl)
    return inl.mean(axis=0), len(inl)


class Bot:
    def __init__(self, backend, cfg: BotConfig | None = None, det_cfg: DetectorConfig | None = None,
                 classifier=None):
        self.be = backend
        self.cfg = cfg or BotConfig()
        if det_cfg is None:
            # With the learned classifier the geometric gates can stay permissive (it was
            # trained on those candidates); without it, use stricter hand-tuned rules.
            det_cfg = DetectorConfig(min_solidity=0.0, max_clutter=1.0) if classifier else DetectorConfig()
        if self.cfg.ignore_top is not None:
            det_cfg.ignore_top = self.cfg.ignore_top
        if self.cfg.ignore_bottom is not None:
            det_cfg.ignore_bottom = self.cfg.ignore_bottom
        self.det = TokenDetector(det_cfg, classifier)
        self.tracker = TokenTracker()
        self.speed_px = None if self.cfg.speed is None else self.cfg.speed * self.cfg.height
        self.pos = np.zeros(2)  # dead-reckoned player position, screen px, start = (0,0)
        self.blacklist: list[tuple[float, float, float]] = []  # world x, y, expiry
        self.visited: list[tuple[float, float, float]] = []  # world x, y, time
        # Screen-fixed things (HUD icons, buttons): [x, y, score]. A candidate that stays
        # at the same screen spot while the character walks is part of the HUD, not the
        # world. score >= 2 means banned for the rest of the run.
        self.hud: list[list[float]] = []
        self._top_crop: int | None = None
        self._frame_shape = None
        self.stats = {"speed_updates": 0, "visible": 0, "reached": 0, "blacklisted": 0, "frames": 0, "moves": 0, "hud": 0}
        self._iter = 0
        self.last_dets: list[Detection] = []
        for d in (self.cfg.debug_dir, self.cfg.record_dir):
            if d:
                os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------ utils
    def log(self, *a):
        if self.cfg.verbose:
            print(time.strftime("%H:%M:%S"), *a, flush=True)

    def viewport(self, frame: np.ndarray) -> np.ndarray:
        """Crop the window title bar (if the capture includes one)."""
        if frame.shape != self._frame_shape:
            self._frame_shape = frame.shape
            self._top_crop = 0
            if getattr(self.be, "includes_titlebar", False):
                v = cv2.cvtColor(frame[: frame.shape[0] // 10], cv2.COLOR_BGR2HSV)[..., 2]
                dark_rows = (v < 80).mean(axis=1) > 0.85
                n = 0
                while n < len(dark_rows) and dark_rows[n]:
                    n += 1
                self._top_crop = n
        return frame[self._top_crop :] if self._top_crop else frame

    def center(self, vp: np.ndarray) -> tuple[float, float]:
        h, w = vp.shape[:2]
        ox, oy = self.cfg.player_offset
        return (w / 2 + ox * h, h / 2 + oy * h)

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

    # ------------------------------------------------------------ HUD filter
    def _hud_radius(self) -> float:
        return 0.025 * self.cfg.height

    def _is_hud(self, x: float, y: float) -> bool:
        r2 = self._hud_radius() ** 2
        return any(s >= 2 and (x - hx) ** 2 + (y - hy) ** 2 < r2 for hx, hy, s in self.hud)

    def _learn_hud(self, before, after, disp, verified: bool) -> None:
        """Mark detections that did not move on screen although the world shifted by
        `disp`. `verified` = at least two other static tokens confirmed the world really
        moved (so the character wasn't stuck); then one observation is enough, otherwise
        two."""
        h = self.cfg.height
        tol2 = (0.012 * h) ** 2
        r2 = self._hud_radius() ** 2
        mv = np.asarray(disp, float)  # world moved on screen by -disp
        mtol2 = (0.15 * float(np.linalg.norm(mv)) + 8.0) ** 2

        def near(x, y, pts, t2):
            return any((x - q.x) ** 2 + (y - q.y) ** 2 < t2 for q in pts)

        fixed = []
        for d in after:
            # Explained by world motion: some earlier detection moved onto this spot.
            if near(d.x + mv[0], d.y + mv[1], before, mtol2):
                continue
            same = [b for b in before if d.color == b.color and (d.x - b.x) ** 2 + (d.y - b.y) ** 2 < tol2]
            # ...or the object that was here before shows up where the world moved it.
            if not same or all(near(b.x - mv[0], b.y - mv[1], after, mtol2) for b in same):
                continue
            fixed.append(d)
        # Unverified move and most of the scene stayed put: the character was probably
        # stuck (or the game ignored the keys), so this says nothing about the HUD.
        if not verified and len(fixed) >= 3 and len(fixed) >= 0.5 * len(after):
            return
        for d in fixed:
            spot = next((s for s in self.hud if (d.x - s[0]) ** 2 + (d.y - s[1]) ** 2 < r2), None)
            if spot is None:
                spot = [d.x, d.y, 0.0]
                self.hud.append(spot)
            was = spot[2] >= 2
            spot[2] += 2.0 if verified else 1.0
            if spot[2] >= 2 and not was:
                self.stats["hud"] += 1
                self.log(f"ignoring screen-fixed object at ({d.x:.0f},{d.y:.0f}) [{d.color}] (HUD)")

    # --------------------------------------------------------------- movement
    def plan(self, dx: float, dy: float):
        """Split a screen displacement into (keys, seconds) phases: diagonal then straight."""
        sp = self.speed_px
        ax, ay = abs(dx), abs(dy)
        hx = "d" if dx > 0 else "a"
        hy = "s" if dy > 0 else "w"
        phases = []
        m = min(ax, ay)
        if m > 2:
            phases.append(({hx, hy}, m * math.sqrt(2) / sp))
        if ax - m > 2:
            phases.append(({hx}, (ax - m) / sp))
        elif ay - m > 2:
            phases.append(({hy}, (ay - m) / sp))
        return phases

    def execute(self, phases, max_t: float) -> np.ndarray:
        """Run planned phases (truncated to max_t seconds). Returns predicted displacement."""
        disp = np.zeros(2)
        left = max_t
        for keys, t in phases:
            t = min(t, left)
            if t <= 0.01:
                break
            if not self.cfg.dry_run:
                self.be.set_keys(keys)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < t:
                time.sleep(min(0.005, t - (time.perf_counter() - t0)) if t > 0 else 0)
            v = np.sum([KEY_DIRS[k] for k in keys], axis=0)
            v = v / np.linalg.norm(v)
            disp += v * self.speed_px * t
            left -= t
        if not self.cfg.dry_run:
            self.be.release_all()
        return disp if not self.cfg.dry_run else np.zeros(2)

    def _static_points(self) -> np.ndarray:
        pts = [(t.x, t.y) for t in self.tracker.confirmed(self.cfg.min_hits)]
        return np.array(pts) if pts else np.zeros((0, 2))

    @staticmethod
    def _det_points(dets) -> np.ndarray:
        return np.array([(d.x, d.y) for d in dets]) if dets else np.zeros((0, 2))

    def move(self, dx: float, dy: float, max_t: float):
        """Move by (dx, dy) screen px, then re-observe and correct odometry/speed from
        how the static tokens shifted. Returns (reached_whole_plan, vp, c, dets)."""
        before = self._static_points()
        before_dets = list(self.last_dets)
        phases = self.plan(dx, dy)
        total = sum(t for _, t in phases)
        disp = self.execute(phases, max_t)
        self.stats["moves"] += 1
        time.sleep(0.06)  # let the character settle and the stream catch up
        vp, c, dets = self.observe(fresh=True)
        L = float(np.linalg.norm(disp))
        pred = disp.copy()
        verified = False
        if vp is not None and L > 25:
            shift, n = measure_shift(before, self._det_points(dets), -disp, tol=0.35 * L + 8,
                                     min_inliers=1)
            if shift is not None:
                ratio = float(np.linalg.norm(shift)) / L
                cos = float(np.dot(shift, -disp)) / (np.linalg.norm(shift) * L + 1e-9)
                if cos > 0.97 and 0.6 < ratio < 1.6:
                    # Smoothed speed update (walk speed changes with haste buffs etc.);
                    # trust the measurement for odometry.
                    self.speed_px *= 1.0 + (0.25 if n >= 2 else 0.12) * (ratio - 1.0)
                    disp = -shift
                    verified = n >= 2
                    self.stats["speed_updates"] += 1
        self.pos += disp
        if vp is None:
            self.tracker.clear()
            return False, vp, c, dets
        if float(np.linalg.norm(pred)) >= 0.05 * self.cfg.height:
            self._learn_hud(before_dets, dets, disp, verified)
        if self.hud:
            dets = [d for d in dets if not self._is_hud(d.x, d.y)]
            self.tracker.tracks = [t for t in self.tracker.tracks if not self._is_hud(t.x, t.y)]
        self.tracker.update(dets, shift=tuple(-disp))
        self.last_dets = dets
        return total <= max_t + 1e-6, vp, c, dets

    # ------------------------------------------------------------ calibration
    def calibrate(self) -> None:
        """Measure walking speed (screen px/s) from how static tokens shift during
        short left/right steps. Falls back to a default and refines while running."""
        h = self.cfg.height
        if self.speed_px is not None:
            return
        self.log("calibrating walk speed (short left/right steps)...")
        guess = 0.55 * h
        hold = 0.35
        estimates = []
        deadline = time.time() + 12.0
        for attempt in range(8):
            if time.time() > deadline:
                break
            # Wait (up to ~3 s) for tokens seen standing still; one is enough, the
            # median of three steps rejects a bad match.
            t0 = time.time()
            while len(self.tracker.confirmed(self.cfg.min_hits)) < 2 and time.time() - t0 < 3:
                _, _, dets = self.observe()
                self.tracker.update(dets)
            before = self._static_points()
            if len(before) < 1:
                continue
            key = "d" if attempt % 2 == 0 else "a"
            sign = -1.0 if key == "d" else 1.0
            self.be.set_keys({key})
            time.sleep(hold)
            self.be.release_all()
            time.sleep(0.25)
            _, _, d1 = self.observe(fresh=True)
            _, _, d2 = self.observe()
            after = self._det_points(d1 + d2)
            exp = (sign * guess * hold, 0.0)
            shift, n = measure_shift(before, after, exp, tol=0.6 * guess * hold + 10, min_inliers=1)
            # Re-seed the tracker in the new position either way.
            self.tracker.clear()
            self.tracker.update(d2)
            ok = shift is not None and sign * shift[0] > 15 and abs(shift[1]) < 0.3 * abs(shift[0])
            self.pos -= np.asarray(shift if ok else exp, float)  # keep odometry honest
            if ok:
                estimates.append(abs(shift[0]) / hold)
                self.log(f"  step {key}: {abs(shift[0]):.0f}px in {hold}s ({n} tokens agree)")
            if len(estimates) >= 3:
                break
        if estimates:
            self.speed_px = float(np.median(estimates))
        else:
            self.speed_px = guess
            self.log("  not enough tokens on screen to calibrate; using default (refined while running)")
        self.log(f"walk speed = {self.speed_px:.0f} px/s ({self.speed_px / h:.2f} frame-heights/s)")

    # ----------------------------------------------------------- target logic
    def world(self, x: float, y: float, c) -> np.ndarray:
        return self.pos + np.array([x - c[0], y - c[1]])

    def pick_target(self, c, now: float):
        h = self.cfg.height
        leash = self.cfg.leash * h
        self.blacklist = [b for b in self.blacklist if b[2] > now]
        self.visited = [v for v in self.visited if now - v[2] < 4.0]
        best, best_cost = None, float("inf")
        for t in self.tracker.confirmed(self.cfg.min_hits):
            wp = self.world(t.x, t.y, c)
            if np.linalg.norm(wp) > leash:
                continue
            if any(math.hypot(wp[0] - bx, wp[1] - by) < 0.04 * h for bx, by, _ in self.blacklist):
                continue
            # Still there well after we walked onto it -> not collectible (or not a token).
            stale = [v for v in self.visited if now - v[2] > 0.6 and math.hypot(wp[0] - v[0], wp[1] - v[1]) < 0.035 * h]
            if stale:
                self.blacklist.append((wp[0], wp[1], now + 10.0))
                self.stats["blacklisted"] += 1
                continue
            dist = math.hypot(t.x - c[0], t.y - c[1])
            cost = dist / self.cfg.priority.get(t.color, 1.0)
            if cost < best_cost:
                best, best_cost = t, cost
        return best

    # ------------------------------------------------------------------- main
    def wait_for_focus(self) -> None:
        if self.be.is_focused():
            return
        self.be.release_all()
        self.log("game window not focused - paused (click the game to resume)")
        while not self.be.is_focused():
            time.sleep(0.5)
        self.tracker.clear()
        self.log("resumed")

    def run(self) -> None:
        cfg = self.cfg
        if not cfg.dry_run:
            if not self.be.focus():
                self.log("could not focus the game window automatically")
            self.wait_for_focus()
        if cfg.dry_run and self.speed_px is None:
            self.speed_px = 0.55 * cfg.height
        self.calibrate()
        start = time.time()
        last_focus_check = 0.0
        last_report = time.time()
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
            if not cfg.dry_run and now - last_focus_check > 1.0:
                last_focus_check = now
                self.wait_for_focus()

            target = self.pick_target(c, now) if vp is not None else None
            self._debug(vp, c, dets, target)
            if target is not None:
                dx, dy = target.x - c[0], target.y - c[1]
                wp = self.world(target.x, target.y, c)
                reached, vp, c, dets = self.move(dx, dy, cfg.max_segment)
                if reached and vp is not None:
                    self.stats["reached"] += 1
                    self.visited.append((wp[0], wp[1], time.time()))
                    self.tracker.tracks = [
                        t for t in self.tracker.tracks
                        if math.hypot(*(self.world(t.x, t.y, c) - wp)) > 0.03 * cfg.height
                    ]
                continue
            # No target: drift back toward the start point if we wandered off.
            home = -self.pos
            if np.linalg.norm(home) > 0.25 * cfg.leash * cfg.height:
                _, vp, c, dets = self.move(home[0], home[1], cfg.max_segment)
                continue
            vp, c, dets = self.observe()
            self.tracker.update(dets)
            self.last_dets = dets
            if time.time() - last_report > 30:
                last_report = time.time()
                self.report()
        self.report()

    def report(self) -> None:
        s = self.stats
        self.log(
            f"tokens walked to: {s['reached']}  moves: {s['moves']}  "
            f"avg tokens on screen: {s['visible'] / max(s['frames'], 1):.2f}  "
            f"ignored: {s['blacklisted']}  HUD spots: {s['hud']}  speed: {self.speed_px:.0f}px/s ({s['speed_updates']} updates)  "
            f"offset from start: ({self.pos[0]:.0f},{self.pos[1]:.0f})"
        )

    def _debug(self, vp, c, dets, target) -> None:
        if vp is None or not (self.cfg.debug_dir or self.cfg.record_dir):
            return
        self._iter += 1
        if self._iter % self.cfg.debug_every:
            return
        if self.cfg.record_dir:
            cv2.imwrite(os.path.join(self.cfg.record_dir, f"{time.time():.2f}.png"), vp)
        if not self.cfg.debug_dir:
            return
        img = draw(vp, dets, c, self.tracker.confirmed(self.cfg.min_hits))
        if target is not None:
            cv2.line(img, (int(c[0]), int(c[1])), (int(target.x), int(target.y)), (0, 255, 255), 2)
        cv2.imwrite(os.path.join(self.cfg.debug_dir, f"{self._iter:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
