# Snowcraft (fan remake)

Video:
[![Gameplay video](https://img.youtube.com/vi/JMVKR-cRgq8/maxresdefault.jpg)](https://www.youtube.com/watch?v=JMVKR-cRgq8)

Screenshots:
![Adventure mode](screenshots/Screenshot_2026-12-09_21-32-25.png)

![Classic / battle snowball fight](screenshots/Screenshot_2026-12-09_20-30-07.png)

A fan remake of **Snowcraft**, the classic Director holiday snowball fight.

All due copyright and credit go to the original developers (Nicholson NY / the Snowcraft team). This is an unofficial fan project — please don’t sue me; I’m just a fan who wanted more snowball fights.

## What is this?

Snowcraft was a small Macromedia Director game: reds on the right, greens on the left, drag-to-aim, charge a throw, clear the other side. This rebuild uses the original pictures, sounds, and level layouts extracted from `Snowcraft.exe`, rewritten in Python (pygame).

**Classic feel — play as Red.** Pick **Play as Red (default)** and hit Start. You get the original side: three reds you control with the mouse, AI greens marching in. Levels escalate the old way (plus a brutal final wave).

**You’ve always dreamed of it — play as Green.** Same fight, other side of the field. You control the greens; the AI plays red. Same rules, new perspective.

**Extras in this remake**

- **Battle** — huge AI vs AI brawl. Spectate, or join as **Red** / **Green** and click a kid to claim them (AI leaves that one alone). AI seeks living foes so the fight actually ends. In Battle and 1vs1 only, both sides take **3 hits** (classic stays 2 for red / 3 for green).
- **1vs1** — two-player on one machine: **6 greens vs 6 reds**. Red uses the mouse (throws top-left). Green uses arrow keys + Space — move while charging, Page Up/Down to pick a kid (same cyan feet circle as classic red select; throws bottom-right). Wipe the other team to win.
- **Adventure** — trek as a tougher red kid toward the upper-left, clear encounters, face a yellow boss. **1 Player** or **2 Players coop**: keyboard player aims with movement; mouse player click-drags their kid like classic (power bar while held, throw fixed upper-left). This mode will grow over time.
- **`-c`** — jump straight to the last classic level.

## Run it

Needs Python 3 with **pygame** and **numpy** (Windows, macOS, or Linux).

From this folder:

```bash
python snowcraft.py
```

On Windows you can also use `py snowcraft.py` if `python` isn’t on your PATH.

Optional: start on the last classic level:

```bash
python snowcraft.py -c
```

### Controls

| Mode | Controls |
|------|----------|
| Classic (Red) | Mouse — drag a kid, hold to charge, release to throw (top-left) |
| Classic (Green) | Mouse — same, throws bottom-right |
| Battle (join) | Click a kid of your color to claim · Red: mouse drag · Green: arrows + Space (can move while charging) |
| 1vs1 | **Red:** mouse drag (6 kids). **Green:** arrows + Space (move while charging) · Page Up/Down pick kid (cyan feet circle) · throws bottom-right |
| Adventure 1P | Arrows move · Space charge/throw (aim = last move direction; power bar while held) |
| Adventure 2P coop | **P1:** arrows + Space (aims). **P2:** click-drag kid like classic · power bar while held · release throws (fixed upper-left) |
| Anywhere | Esc — back / submenu back / quit from main menu |

## Feedback & contributions

Feedback and contributions are more than welcome — ideas, bug reports, art, balance tweaks, adventure content, whatever makes the snow denser.

## Disclaimer (again)

Not affiliated with the original authors. Art and audio come from the original game for nostalgia and preservation-minded play. If you’re a rights holder and want this taken down or credited differently, reach out and we’ll sort it out like civilized snowballers.
