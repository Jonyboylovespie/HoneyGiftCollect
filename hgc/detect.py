"""Token detection for a top-down Bee Swarm Simulator camera.

Tokens are upright spinning discs. Seen from above (with a little perspective) they show
up as an elongated bar / thin ellipse with a single-colour rim (gold, silver/white,
cyan, ...). Bees are roughly square cubes with small level plates, and the field is a
uniform green, so per-colour connected components filtered by size and elongation pick
out tokens cheaply. A small tracker then requires a candidate to stay put for a few
frames (tokens are static in the world, bees keep flying around).

All size thresholds are fractions of the frame height so any capture size works.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    # Field (background) colour in OpenCV HSV (H: 0-180).
    field_hue: tuple[int, int] = (40, 80)
    field_min_sat: int = 70
    # Token bar size limits, as a fraction of frame height.
    min_len: float = 0.026
    max_len: float = 0.085
    min_thick: float = 0.006
    max_thick: float = 0.045
    min_aspect: float = 1.7
    min_fill: float = 0.45
    # Max fraction of dark "bee level plate" pixels around a candidate.
    max_clutter: float = 0.12
    # Token bars are convex; star icons + digits or curved swing trails are not.
    min_solidity: float = 0.45
    # Ignore a disc around the player (tokens there are being collected already).
    player_radius: float = 0.09
    # UI regions to ignore (fractions of frame height/width): top bar, bottom hotbar.
    ignore_top: float = 0.16
    # 0.22 (was 0.13): on the Windows client at ~700 px tall the ability/buff icons above
    # the hotbar sit at y/h ~0.79-0.84 and were accepted as static "tokens" every frame.
    ignore_bottom: float = 0.22
    ignore_left: float = 0.0
    ignore_right: float = 0.0


@dataclass
class Detection:
    x: float
    y: float
    length: float
    thick: float
    color: str
    score: float = 0.0
    clutter: float = 0.0
    solidity: float = 0.0
    angle: float = 0.0  # long-axis angle, degrees
    fill: float = 0.0
    prob: float = 1.0  # classifier probability that this is a token


# (name, hue range) for saturated colours; "white" handled separately.
HUE_CLASSES = [
    ("gold", (12, 34)),
    ("cyan", (82, 104)),
    ("blue", (104, 125)),
    ("red", (0, 11)),
    ("red2", (165, 181)),
    ("purple", (125, 165)),
    ("lime", (34, 40)),
]


class TokenDetector:
    def __init__(self, cfg: DetectorConfig | None = None, classifier=None) -> None:
        self.cfg = cfg or DetectorConfig()
        self.classifier = classifier
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def roi_mask(self, h: int, w: int, center: tuple[float, float]) -> np.ndarray:
        c = self.cfg
        m = np.zeros((h, w), np.uint8)
        y0 = int(h * c.ignore_top)
        y1 = int(h * (1 - c.ignore_bottom))
        x0 = int(w * c.ignore_left)
        x1 = int(w * (1 - c.ignore_right))
        m[y0:y1, x0:x1] = 255
        cv2.circle(m, (int(center[0]), int(center[1])), int(h * c.player_radius), 0, -1)
        return m

    def detect(self, bgr: np.ndarray, center: tuple[float, float]) -> list[Detection]:
        c = self.cfg
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        roi = self.roi_mask(h, w, center)

        field_m = cv2.inRange(hsv, (c.field_hue[0], c.field_min_sat, 0), (c.field_hue[1], 255, 255))
        # Normalise brightness to daytime using the field as reference (in-game night
        # darkens everything; thresholds below are tuned for a field V of ~158).
        fv = V[::8, ::8][field_m[::8, ::8] > 0]
        if fv.size > 100:
            gain = float(np.clip(158.0 / max(float(np.median(fv)), 1.0), 1.0, 3.0))
            if gain > 1.05:
                V = cv2.convertScaleAbs(V, alpha=gain)
                hsv = cv2.merge((H, S, V))
        fg = cv2.bitwise_and(cv2.bitwise_not(field_m), roi)
        self.last_hsv = hsv
        self.last_field = field_m

        # Only process the bounding box of non-field pixels (the swarm area).
        bx, by, bw_, bh_ = cv2.boundingRect(fg)
        if bw_ == 0 or bh_ == 0:
            return []
        sl = (slice(by, by + bh_), slice(bx, bx + bw_))
        hsv_c, H_c, fg_c = hsv[sl], H[sl], fg[sl]

        masks: list[tuple[str, np.ndarray]] = []
        bright_sat = cv2.bitwise_and(cv2.inRange(hsv_c, (0, 110, 120), (180, 255, 255)), fg_c)
        for name, (lo, hi) in HUE_CLASSES:
            masks.append((name, cv2.bitwise_and(cv2.inRange(H_c, lo, hi - 1), bright_sat)))
        masks.append(("white", cv2.bitwise_and(cv2.inRange(hsv_c, (0, 0, 165), (180, 70, 255)), fg_c)))
        # Pale cyan (desaturated light blue) rims.
        masks.append(("palecyan", cv2.bitwise_and(cv2.inRange(hsv_c, (80, 40, 170), (110, 130, 255)), fg_c)))
        # Dark-grey bee level plates (translucent dark over green).
        dark = cv2.bitwise_and(cv2.inRange(hsv_c, (0, 0, 0), (180, 255, 115)), fg_c)

        min_len, max_len = c.min_len * h, c.max_len * h
        min_t, max_t = c.min_thick * h, c.max_thick * h
        min_area = min_len * min_t * c.min_fill
        ch, cw = bh_, bw_

        out: list[Detection] = []
        for name, m in masks:
            if cv2.countNonZero(m) < min_area:
                continue
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                x0, y0, bw, bh = cv2.boundingRect(cnt)
                if max(bw, bh) > max_len * 1.2 or max(bw, bh) < min_len * 0.7:
                    continue
                poly_area = cv2.contourArea(cnt)
                # Pixel count of a rasterised blob ~ polygon area + half its perimeter.
                area = poly_area + 0.5 * cv2.arcLength(cnt, True) + 1.0
                if area < min_area:
                    continue
                (_, _), (rw, rh), ang = cv2.minAreaRect(cnt)
                L, T = max(rw, rh) + 1.0, max(min(rw, rh), 0.0) + 1.0
                if rh > rw:
                    ang += 90.0
                if not (min_len <= L <= max_len and min_t <= T <= max_t):
                    continue
                aspect = L / T
                fill = min(area / (L * T), 1.0)
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity = poly_area / hull_area if hull_area > 0 else 0.0
                if aspect < c.min_aspect or fill < c.min_fill or solidity < c.min_solidity:
                    continue
                # Bees carry dark level plates ("20") on both sides; tokens sit on
                # open field or sparkles. Measure dark clutter around the blob.
                pad = int(L * 0.5)
                ys, ye = max(0, y0 - pad), min(ch, y0 + bh + pad)
                xs, xe = max(0, x0 - pad), min(cw, x0 + bw + pad)
                clutter = float(cv2.countNonZero(dark[ys:ye, xs:xe])) / max(1, (ye - ys) * (xe - xs))
                if clutter > c.max_clutter:
                    continue
                mo = cv2.moments(cnt)
                if mo["m00"] > 0:
                    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
                else:
                    cx, cy = x0 + bw / 2, y0 + bh / 2
                score = min(aspect / 3.0, 1.5) + fill - 2.0 * clutter
                out.append(Detection(float(cx + bx), float(cy + by), L, T, name, score,
                                     clutter, solidity, ang, fill))
        out = _nms(out, 0.03 * h)
        if self.classifier is not None and out:
            out = self.classifier.filter(bgr, hsv, field_m, out, h)
        return out


def _nms(dets: list[Detection], radius: float) -> list[Detection]:
    dets = sorted(dets, key=lambda d: -d.score)
    keep: list[Detection] = []
    for d in dets:
        if all((d.x - k.x) ** 2 + (d.y - k.y) ** 2 > radius * radius for k in keep):
            keep.append(d)
    return keep


@dataclass
class Track:
    x: float
    y: float
    color: str
    hits: int = 1
    misses: int = 0
    age: int = 1


@dataclass
class TokenTracker:
    """Associates detections across frames in screen space.

    `shift` lets the caller tell the tracker how far the world moved on screen since the
    previous frame (e.g. while walking), so static tokens keep matching.
    """

    match_radius: float = 12.0
    max_misses: int = 3
    tracks: list[Track] = field(default_factory=list)

    def update(self, dets: list[Detection], shift: tuple[float, float] = (0.0, 0.0)) -> list[Track]:
        for t in self.tracks:
            t.x += shift[0]
            t.y += shift[1]
            t.age += 1
        used = set()
        r2 = self.match_radius**2
        for d in dets:
            best, bd = None, r2
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                dd = (t.x - d.x) ** 2 + (t.y - d.y) ** 2
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                self.tracks.append(Track(d.x, d.y, d.color))
                used.add(len(self.tracks) - 1)
            else:
                t = self.tracks[best]
                t.x = 0.5 * t.x + 0.5 * d.x
                t.y = 0.5 * t.y + 0.5 * d.y
                t.hits += 1
                t.misses = 0
                used.add(best)
        for i, t in enumerate(self.tracks):
            if i not in used:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return self.tracks

    def confirmed(self, min_hits: int = 2) -> list[Track]:
        return [t for t in self.tracks if t.hits >= min_hits and t.misses == 0]

    def clear(self) -> None:
        self.tracks.clear()


def draw(bgr: np.ndarray, dets, center, tracks=None) -> np.ndarray:
    img = bgr.copy()
    for d in dets:
        cv2.circle(img, (int(d.x), int(d.y)), int(d.length / 2) + 3, (0, 0, 255), 2)
        cv2.putText(img, d.color, (int(d.x) + 8, int(d.y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for t in tracks or []:
        cv2.drawMarker(img, (int(t.x), int(t.y)), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.drawMarker(img, (int(center[0]), int(center[1])), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
    return img
