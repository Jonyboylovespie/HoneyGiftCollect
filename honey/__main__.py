"""python -m honey [options]  (or python -m hgc --honey [options])

Finds honey tokens and walks onto them.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="honey")
    p.add_argument("--model", default=None, help="classifier .pkl (default: honey/honey_hgb.pkl)")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--min-hits", type=int, default=4, help="frames a candidate must be seen before walking to it")
    p.add_argument("--leash", type=float, default=0.8, help="max distance from start, in screen heights")
    p.add_argument("--speed", type=float, default=None)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--debug-dir", default=None)
    p.add_argument("--debug-every", type=int, default=5)
    p.add_argument("--window-index", type=int, default=0)
    p.add_argument("--pos-log", default=None, help="test aid: log the character's position after every move")
    a = p.parse_args(argv)

    from hgc.bot import BotConfig
    from hgc.windows_backend import WindowsBackend

    from .bot import HoneyBot
    from .hgb import DEFAULT, HoneyHGB

    clf = HoneyHGB(Path(a.model) if a.model else DEFAULT, a.threshold)
    print(f"model: {Path(a.model or DEFAULT).name}  threshold: {clf.threshold:.2f}  min_hits: {a.min_hits}")
    be = WindowsBackend(height=720, fps=10, window_index=a.window_index)
    cfg = BotConfig(height=720, fps=10, speed=a.speed, leash=a.leash, min_hits=a.min_hits, duration=a.duration,
                    debug_dir=a.debug_dir, debug_every=a.debug_every, priority={})
    bot = HoneyBot(be, cfg, clf)
    bot.pos_log = a.pos_log
    print("Honey mode running. F8 pauses/resumes.", flush=True)
    try:
        bot.run()
    except KeyboardInterrupt:
        bot.report()
    finally:
        be.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
