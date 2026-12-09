# Snowcraft (fan remake)

![Adventure mode](screenshots/Screenshot_2026-12-09_21-32-25.png)

![Classic / battle snowball fight](screenshots/Screenshot_2026-12-09_20-30-07.png)

A fan remake of **Snowcraft**, the classic Director holiday snowball fight.

All due copyright and credit go to the original developers (Nicholson NY / the Snowcraft team). This is an unofficial fan project — please don’t sue me; I’m just a fan who wanted more snowball fights.

## What is this?

Snowcraft was a small Macromedia Director game: reds on the right, greens on the left, drag-to-aim, charge a throw, clear the other side. This rebuild uses the original pictures, sounds, and level layouts extracted from `Snowcraft.exe`, rewritten in Python (pygame).

**Classic feel — play as Red.** Pick **Play as Red (default)** and hit Start. You get the original side: three reds you control with the mouse, AI greens marching in. Levels escalate the old way (plus a brutal final wave).

**You’ve always dreamed of it — play as Green.** Same fight, other side of the field. You control the greens; the AI plays red. Same rules, new perspective.

**Extras in this remake**

- **Battle Demo** — huge AI vs AI brawl (spectate the chaos).
- **Adventure** — solo trek as one tougher red kid (arrows + Space, no mouse). Walk the snow toward the upper-left, clear encounters, and face a yellow boss. This mode will grow over time.
- **`-c`** — jump straight to the last classic level.

Version folders live under `python/` (`v0.1`, `v0.2`, `v0.3`, …). Newest gameplay is in the latest version.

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
| Classic / Green fight | Mouse — drag a kid, hold to charge, release to throw |
| Adventure | Arrow keys (or WASD) to move · hold Space to charge · release to throw (aim = last move direction) |
| Anywhere | Esc — back to menu (or quit from the menu) |

## Feedback & contributions

Feedback and contributions are more than welcome — ideas, bug reports, art, balance tweaks, adventure content, whatever makes the snow denser.

If you open a PR or drop notes, say which version folder you touched (`python/v0.3` is current). Older version folders are left frozen on purpose.

## Disclaimer (again)

Not affiliated with the original authors. Art and audio come from the original game for nostalgia and preservation-minded play. If you’re a rights holder and want this taken down or credited differently, reach out and we’ll sort it out like civilized snowballers.
