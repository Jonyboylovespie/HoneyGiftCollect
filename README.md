# HoneyGiftCollect

Lightweight Bee Swarm Simulator helper that walks your character to the tokens your
bees spawn (Honey Gift and every other token) before they despawn.

* Screen-reading only: it looks at the game window and presses **W/A/S/D**, nothing else.
* Lightweight: ~10 % of one CPU core, ~180 MB RAM, no GPU. Frames are captured at
  10 fps and downscaled before any processing; detection takes ~3 ms per frame.
* Works on **Linux (Sober, KDE Plasma Wayland)** and **Windows (Roblox client)**.

## How it works

1. Grabs the game window at 1280x720, 10 fps.
2. Finds token candidates: tokens are spinning discs that look like short bars or
   ellipses with a gold / cyan / silver rim on the plain green field.
3. A tiny trained classifier (`hgc/token_model.npz`, logistic regression on HOG + colour
   features) rejects bees and effects.
4. A candidate must stay put for 3 frames (tokens are static, bees move).
5. Walks to the best one: nearest first, gold (honey) tokens weighted 3x by default.
   Moves are precisely timed key presses, re-checked at least every 0.45 s.
6. Measures its own walk speed from how static tokens shift on screen. It calibrates
   at start (two or three short left/right steps) and keeps refining while it runs.
7. Dead-reckons its position and never walks further than `--leash` from where it
   started, so it stays in your field. Returns toward the start when nothing is on screen.
8. Anything it walked onto that is still there afterwards gets ignored for 10 s, which
   stops it chasing things that aren't collectable.
9. Anything that stays at the same spot on screen while the character walks (HUD
   icons, buttons) is part of the interface, not the world, and is ignored for the rest
   of the run. This needs movement, so `--dry-run` can't learn it; there you can widen
   the ignored UI bands with `--ignore-top` / `--ignore-bottom` (fractions of frame
   height, defaults 0.16 / 0.13).

## Game setup (both platforms)

* Stand in the field you want to farm with your bees gathering.
* **Camera: straight top-down, zoomed out** so the swarm area fits on screen, with
  "up" on screen = **W** (default camera orientation). This is the view it was built
  and tested with.
* Keep the game window visible and focused while it runs.

## Linux (Sober on KDE Plasma Wayland)

System packages (Fedora names): `python3-gobject gstreamer1-plugins-good
pipewire-gstreamer python3-dbus python3-evdev`. Your user needs write access to
`/dev/uinput` (virtual keyboard). On Fedora that is already granted to the logged-in
user through an ACL; otherwise add a udev rule.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m hgc
```

The first run opens KDE's screen-share dialog: pick the **Sober** window and keep
"allow without asking next time" ticked. Later runs start without the dialog (the grant
is stored in `~/.local/state/honeygiftcollect/`).

* **Pause:** click any other window. It pauses within 1 s and releases all keys.
  Click the game again to resume.
* **Quit:** Ctrl+C in the terminal.

## Windows (Roblox client)

Install Python 3.10+ from python.org, then in this folder:

```bat
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m hgc
```

or just double-click `run_windows.bat`.

It finds the window titled **Roblox**, captures its client area with `mss`, and sends
hardware scancodes with `SendInput`, which Roblox accepts.

* **Pause/resume:** F8. It also pauses automatically while Roblox isn't the focused
  window.
* **Quit:** Ctrl+C in the console.

> The Windows backend is written against the Win32 API but was developed and tested on
> Linux. Detection and movement logic is shared and tested; if something Windows-specific
> misbehaves, run with `--dry-run --debug-dir dbg` and look at the saved frames.

## Running several copies

Keyboard input always goes to the **focused** window. That is an OS rule on both
Windows and Wayland, and Roblox ignores fake background key messages. So one
desktop can drive **one** game at a time. To farm with several accounts at once, run
one copy per machine or VM. At ~10 % of a core and no GPU, the bot itself is cheap
enough for small VMs; the Roblox client is the heavy part. Use `--height 540` to cut
CPU use further.

## Options

```
--priority "gold=3,white=1.5"  colour weights (gold, white, cyan, palecyan, blue, ...)
--leash 0.55                   max distance from start, in screen-heights
--speed 0.59                   skip calibration (screen-heights per second)
--height 720 / --fps 10        capture size / rate (lower = less CPU)
--dry-run                      detect only, never press keys
--debug-dir DIR                save annotated frames (red circles = tokens,
                               yellow line = current target)
--duration SECONDS             stop automatically
--no-classifier                hand-tuned rules only
--threshold 0.6                classifier strictness
```

The log prints `tokens walked to`, `avg tokens on screen` and the measured walk speed
every 30 s.

## Improving detection

The classifier was trained on frames from one hive, with gold, cyan, silver and pink
tokens. If a token type is missed (or a bee keeps getting chased), record frames while
standing still and retrain:

```bash
python -m hgc --dry-run --record-dir data/frames_new --debug-every 5 --duration 60
python tools/train_classifier.py data/frames_new data/labels_new.json
```

The labels format is documented at the top of `tools/train_classifier.py`; see
`data/labels_session1_positions.json` for the original labels.

## Layout

```
hgc/bot.py              main loop: targeting, timed moves, odometry, calibration
hgc/detect.py           colour/shape candidate detection + tracker
hgc/classify.py         features + logistic-regression token classifier
hgc/token_model.npz     trained weights
hgc/linux_backend.py    Sober/Wayland: portal capture (capture.py) + uinput (control.py)
hgc/windows_backend.py  Roblox/Windows: mss capture + SendInput scancodes
tools/train_classifier.py
data/                   training frames, labels and features
```
