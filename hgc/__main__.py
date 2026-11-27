"""CLI: python -m hgc [options]"""
from __future__ import annotations

import argparse
import sys


def parse_priority(s: str) -> dict[str, float]:
    out = {}
    for part in filter(None, s.split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = float(v or 1)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="hgc",
        description="Walks to and collects Bee Swarm Simulator tokens (top-down camera).",
    )
    p.add_argument("--height", type=int, default=720, help="processing height in px (lower = less CPU)")
    p.add_argument("--fps", type=int, default=10, help="capture frame rate")
    p.add_argument("--speed", type=float, default=None,
                   help="walk speed in frame-heights/s (default: auto-calibrate)")
    p.add_argument("--leash", type=float, default=0.55,
                   help="max distance from start point, in frame-heights (default 0.55)")
    p.add_argument("--priority", type=parse_priority, default={"gold": 3.0},
                   help='rim colour weights, e.g. "gold=3,white=1.5" (colours: gold, white, cyan, '
                        'palecyan, blue, red, red2, purple, lime)')
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    p.add_argument("--dry-run", action="store_true", help="detect only, never press keys")
    p.add_argument("--debug-dir", default=None, help="save annotated frames here")
    p.add_argument("--record-dir", default=None,
                   help="save raw frames here (training data for tools/train_classifier.py)")
    p.add_argument("--debug-every", type=int, default=5, help="save every Nth frame (debug/record)")
    p.add_argument("--ignore-top", type=float, default=None,
                   help="ignore this fraction of the frame height at the top (HUD), default 0.16")
    p.add_argument("--ignore-bottom", type=float, default=None,
                   help="ignore this fraction of the frame height at the bottom (hotbar), default 0.13")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-classifier", action="store_true",
                   help="use only the hand-tuned shape/colour rules")
    p.add_argument("--threshold", type=float, default=None,
                   help="classifier probability needed to count as a token (default from model)")
    p.add_argument("--source", choices=["window", "monitor"], default="window",
                   help="(Linux) what the screen-share dialog shares")
    p.add_argument("--window-index", type=int, default=0,
                   help="(Windows) which Roblox window if several are open")
    args = p.parse_args(argv)
    if args.duration is not None:
        # Watchdog: if a timed run overruns, print every thread's stack and exit.
        import faulthandler
        faulthandler.dump_traceback_later(args.duration + 30, exit=True)

    from .bot import Bot, BotConfig

    if sys.platform.startswith("win"):
        from .windows_backend import WindowsBackend
        backend = WindowsBackend(height=args.height, fps=args.fps, window_index=args.window_index)
        print("Running. Press F8 to pause/resume, Ctrl+C in this console to quit.")
    else:
        from .linux_backend import LinuxBackend
        backend = LinuxBackend(height=args.height, fps=args.fps, source=args.source)
        print("Running. Switch to another window to pause, Ctrl+C here to quit.")

    cfg = BotConfig(
        height=args.height, fps=args.fps, speed=args.speed, leash=args.leash,
        priority=args.priority, dry_run=args.dry_run, debug_dir=args.debug_dir, record_dir=args.record_dir,
        debug_every=args.debug_every, duration=args.duration, verbose=not args.quiet,
        ignore_top=args.ignore_top, ignore_bottom=args.ignore_bottom,
    )
    from .classify import load_default

    clf = None if args.no_classifier else load_default(args.threshold)
    if clf is None and not args.no_classifier:
        print("token_model.npz not found - falling back to rule-based detection")
    bot = Bot(backend, cfg, classifier=clf)
    try:
        bot.run()
    except KeyboardInterrupt:
        print("\nstopping")
        bot.report()
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
