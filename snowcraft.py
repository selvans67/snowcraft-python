#!/usr/bin/env python3
"""Snowcraft, a Linux rebuild of the Director 6 holiday game.

The pictures, sounds and level layouts come from the movie embedded in
Snowcraft.exe. The fight is the original Lingo: greens walk to the line and
throw, you drag the reds and charge a throw, two hits drop a red, three drop
a green.

The fight stays the original size. The window is larger and the ground texture
is expanded to fill it, so you can see more snow around the field.
"""

import json
import os
import random
import sys

import numpy as np
import pygame

ROOT = os.path.dirname(os.path.abspath(__file__))
EXTRACTED = os.path.join(ROOT, "extracted")

VERSION = "0.4"
# Unchanged playfield. Larger window; ground art is expanded underneath.
PLAY_W, PLAY_H = 640, 360
STAGE_W, STAGE_H = 1920, 1080
ORIGIN_X = (STAGE_W - PLAY_W) // 2
ORIGIN_Y = (STAGE_H - PLAY_H) // 2
# Score places ground at (296,160) with reg (300,160) → draw at (-4, 0).
GROUND_X = ORIGIN_X - 4
GROUND_Y = ORIGIN_Y
SCORE_FPS = 15
# Director's timer counts in 1/60ths. Behaviors wait on it.
TICK_HZ = 60
PLAYER_SLOTS = 3
PVP_SLOTS = 6

# Adventure: short trek toward the upper-left with 10 encounters.
ADV_LIVES = 3
ADV_ENCOUNTERS = 10
ADV_WORLD_W, ADV_WORLD_H = 2800, 1600
ADV_SPEED = 2.4
# Wide viewport (fight mode keeps the original 640×360 card).
ADV_VIEW_W, ADV_VIEW_H = 1600, 900
ADV_ORIGIN_X = (STAGE_W - ADV_VIEW_W) // 2
ADV_ORIGIN_Y = (STAGE_H - ADV_VIEW_H) // 2
ADV_ZOOM = 1.5  # adventure-only; same viewport, closer camera
# Encounter sizes along the path; the last slot is the yellow boss (count 1).
ADV_WAVES = (1, 1, 2, 2, 2, 3, 3, 3, 4, 1)
ADV_BOSS_HITS = 6  # greens die in 3; boss is twice as tough
LIVES_RED = (180, 40, 40)

# Event-loop frame -> how many AI opponents must fall before the next level.
# Taken from the behavior initializers stored in the score ([#gd: N, #level: L]).
# Last level is new: 3× the second-to-last goal (12 → 36).
LEVELS = [
    {"loop": 35, "goal": 3, "label": 50},
    {"loop": 65, "goal": 5, "label": 70},
    {"loop": 85, "goal": 7, "label": 90},
    {"loop": 105, "goal": 9, "label": 110},
    {"loop": 125, "goal": 12, "label": 130},
    {"loop": 161, "goal": 12, "label": 161},
    {"loop": 161, "goal": 36, "label": None},
]
# Both-AI spectacle: same army size as the final level, each side.
DEMO_ARMY = LEVELS[-1]["goal"]

INK = (20, 60, 90)
MENU_ACCENT = (40, 110, 160)

SOUNDS = {
    "short_chirps": "085_kMoaCfFormat_AIFF.wav",
    "step": "088_kMoaCfFormat_AIFF.wav",
    "laugh": "082_kMoaCfFormat_snd.wav",
    "ugly": "084_kMoaCfFormat_snd.wav",
    "Whoosh": "086_kMoaCfFormat_snd.wav",
    "kids3": "087_kMoaCfFormat_snd.wav",
    "kids2": "089_kMoaCfFormat_snd.wav",
    "kids1": "090_kMoaCfFormat_snd.wav",
    "hit1": "091_kMoaCfFormat_snd.wav",
    "Whoosh Percusive": "092_kMoaCfFormat_snd.wav",
    "Uh": "093_kMoaCfFormat_snd.wav",
    "splat": "094_kMoaCfFormat_snd.wav",
    "Ahhhh!": "083_kMoaCfFormat_WAVE.wav",
    "bird_tweets": "081_kMoaCfFormat_WAVE.wav",
    "hit2": "111_kMoaCfFormat_snd.wav",
}

WHITE = (255, 255, 255)
SKY = (214, 230, 238)

# Green cast names we clone into yellow "Y …" variants for the adventure boss.
YELLOW_SOURCE_NAMES = (
    "G ready", "G windup", "G cock", "G toss", "G Hit", "G Hit2",
    "G ow", "G recover", "G down", "G Walk H1", "G Walk H2",
    "G Walk V1", "G Walk V2", "G yea", "G dead",
)


def front_line(y):
    """Greens throw once they cross this, and reds cannot be dragged past it."""
    return (320 - y) * 2


def green_pixels_to_yellow(image):
    """Recolor green kid pixels to yellow; leave skin/ink alone."""
    src = image.convert()
    arr = pygame.surfarray.array3d(src)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    greenish = (g > r + 20) & (g > b + 20) & (g > 40)
    arr[greenish, 0] = g[greenish]
    arr[greenish, 2] = np.minimum(b[greenish], 40)
    out = pygame.surfarray.make_surface(arr)
    if src.get_flags() & pygame.SRCALPHA:
        out = out.convert_alpha()
    else:
        out = out.convert()
    return out


def to_screen(x, y):
    return x + ORIGIN_X, y + ORIGIN_Y


def to_play(pos):
    return pos[0] - ORIGIN_X, pos[1] - ORIGIN_Y


# Mound crops inside the original 600x320 ground bitmap.
MOUNDS = (
    pygame.Rect(120, 55, 120, 90),
    pygame.Rect(330, 165, 140, 90),
)


def expand_ground(path):
    """One continuous snowfield for the big window, with original mounds stamped on.

    Scaling the whole ground plate left a hard card and giant blurry mounds.
    Here the snow is generated across the full stage, and only the two forts
    are taken from the original art at their real size.
    """
    src = pygame.image.load(path).convert()
    sw, sh = src.get_size()
    px = pygame.surfarray.array3d(src)

    flecks = np.concatenate(
        [
            px[:, :36, :].reshape(-1, 3),
            px[:, sh - 36 :, :].reshape(-1, 3),
            px[:36, :, :].reshape(-1, 3),
            px[sw - 36 :, :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    colored = flecks[np.any(flecks < 248, axis=1)]
    if len(colored):
        flecks = colored

    # Soft vignette from the playfield center (same idea as the original edges).
    yy, xx = np.mgrid[0:STAGE_H, 0:STAGE_W]
    cx = GROUND_X + sw / 2.0
    cy = GROUND_Y + sh / 2.0
    norm = np.sqrt(((xx - cx) / (STAGE_W * 0.48)) ** 2 + ((yy - cy) / (STAGE_H * 0.48)) ** 2)
    t = np.clip((norm - 0.15) / 1.1, 0, 1).astype(np.float32)
    white = np.array([255, 255, 255], dtype=np.float32)
    soft_blue = np.array([238, 245, 250], dtype=np.float32)
    rim_blue = np.array([214, 226, 238], dtype=np.float32)
    deep_blue = np.array([201, 214, 229], dtype=np.float32)
    tone = (
        white * (1 - t)[:, :, None]
        + soft_blue * (t * 0.40)[:, :, None]
        + rim_blue * (t * 0.40)[:, :, None]
        + deep_blue * (t * 0.20)[:, :, None]
    )
    base = np.transpose(tone, (1, 0, 2))

    # Dither flecks: quiet in the bright middle, denser toward the rim.
    dens = np.clip(np.transpose(t, (1, 0)) * 0.42, 0.02, 0.36)
    rng = np.random.default_rng(1998)
    pick = rng.random((STAGE_W, STAGE_H)) < dens
    if pick.any():
        base[pick] = flecks[rng.integers(0, len(flecks), int(pick.sum()))]

    out = pygame.surfarray.make_surface(np.clip(base, 0, 255).astype(np.uint8)).convert()

    # Stamp the two forts at original size (matte out the white snow around them).
    for mound in MOUNDS:
        stamp = src.subsurface(mound).convert_alpha()
        color = pygame.surfarray.array3d(src.subsurface(mound))
        red = color[:, :, 0].astype(np.int16)
        blue = color[:, :, 2].astype(np.int16)
        keep = (red < 230) | ((blue - red) > 14)
        alpha = pygame.surfarray.pixels_alpha(stamp)
        alpha[:] = np.where(keep, 255, 0)
        del alpha
        out.blit(stamp, (GROUND_X + mound.x, GROUND_Y + mound.y))
    return out.convert()


class Game:
    def __init__(self):
        pygame.init()
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self.channel = pygame.mixer.Channel(0)
        except pygame.error:
            self.channel = None
        self.screen = pygame.display.set_mode((STAGE_W, STAGE_H))
        pygame.display.set_caption(f"Snowcraft {VERSION}")
        self.clock = pygame.time.Clock()
        self.cast = {}
        self.by_name = {}
        self.frames = {}
        self.images = {}
        self.sounds = {}
        self._load()
        self.alive = True
        self.mode = "menu"  # menu | score | fight | card | adventure
        self.frame_no = 1
        self.score_acc = 0
        self.ticks = 0
        self.actors = {}
        self.level_index = 0
        self.greens = []
        self.reds = []
        self.balls = []
        self.dead_greens = 0
        self.dead_reds = 0
        self.drag = None
        self.hover = None
        self.flourish = None  # ('win'|'lose'|'demo'|'adventure', until_tick)
        self.player_team = "red"  # "red" (right) or "green" (left)
        self.battle_demo = False
        self.demo_join = None  # None (spectate) | "red" | "green"
        self.demo_hero = None
        self.pvp_battle = False
        self.pvp_green_active = None
        self.pvp_green_charge = False
        self.pvp_green_charge_start = 0
        self.menu_page = "main"  # main | demo | adventure
        self.adv_coop = False
        self.hero_mouse = None
        self.lives_kb = ADV_LIVES
        self.lives_mouse = ADV_LIVES
        self.charge_held_mouse = False
        self.charge_start_mouse = 0
        self.facing_mouse = (-1.0, -0.5)
        self.cheat_last = "-c" in sys.argv
        self.next_channel = 200
        self.menu_rects = {}
        self.nothing = self.mid("nothing")
        self.m_rhit = self.mid("R hit")
        self.m_ghit = self.mid("G Hit")
        self.m_grecover = self.mid("G recover")
        ground = self.cast[self.mid("ground")]
        self.backdrop = expand_ground(os.path.join(EXTRACTED, "sprites", ground["file"]))
        # Snow tile for the scrolling adventure field.
        self.adv_tile = self.backdrop.subsurface(
            pygame.Rect(ORIGIN_X, ORIGIN_Y, PLAY_W, PLAY_H)
        ).convert()
        zw = max(1, int(round(self.adv_tile.get_width() * ADV_ZOOM)))
        zh = max(1, int(round(self.adv_tile.get_height() * ADV_ZOOM)))
        self.adv_tile_zoomed = pygame.transform.scale(self.adv_tile, (zw, zh))
        self._init_adventure_state()

    def _init_adventure_state(self):
        self.hero = None
        self.hero_mouse = None
        self.lives = ADV_LIVES
        self.lives_kb = ADV_LIVES
        self.lives_mouse = ADV_LIVES
        self.cam_x = 0.0
        self.cam_y = 0.0
        self.facing = (-1.0, -0.5)
        self.facing_mouse = (-1.0, -0.5)
        self.charge_held = False
        self.charge_start = 0
        self.charge_held_mouse = False
        self.charge_start_mouse = 0
        self.encounters = []
        self.adv_kills = 0
        self.adv_goal = 0
        self.invuln_until = 0
        self.invuln_until_mouse = 0
        self.adv_coop = False

    def _load(self):
        raw = json.load(open(os.path.join(EXTRACTED, "cast.json")))
        for member in raw["cast"]:
            self.cast[member["member"]] = member
            name = member.get("name") or ""
            if name and name not in self.by_name:
                self.by_name[name] = member["member"]
        self._register_yellow_cast()
        self._register_select_ring()
        for frame in json.load(open(os.path.join(EXTRACTED, "frames.json"))):
            self.frames[frame["frame"]] = frame
        for name, fn in SOUNDS.items():
            path = os.path.join(EXTRACTED, "sounds", fn)
            if self.channel and os.path.exists(path):
                try:
                    self.sounds[name] = pygame.mixer.Sound(path)
                except pygame.error:
                    pass

    def _register_yellow_cast(self):
        """Clone green kid members into yellow-named variants (recolored on load)."""
        next_id = max(self.cast) + 1
        for src_name in YELLOW_SOURCE_NAMES:
            if src_name not in self.by_name:
                continue
            src = self.cast[self.by_name[src_name]]
            y_name = "Y" + src_name[1:]  # "G ready" → "Y ready"
            if y_name in self.by_name:
                continue
            entry = dict(src)
            entry["member"] = next_id
            entry["name"] = y_name
            entry["yellow"] = True
            self.cast[next_id] = entry
            self.by_name[y_name] = next_id
            next_id += 1

    def _register_select_ring(self):
        """Cyan feet circle from R pop, without the red kid — for green battle select."""
        if "select ring" in self.by_name:
            return
        pop = self.cast[self.by_name["R pop"]]
        next_id = max(self.cast) + 1
        self.cast[next_id] = {
            "member": next_id,
            "name": "select ring",
            "file": "select_ring.png",
            "regX": pop.get("regX") or 33,
            "regY": pop.get("regY") or 29,
            "width": pop.get("width") or 63,
            "height": pop.get("height") or 49,
            "alpha": True,
        }
        self.by_name["select ring"] = next_id

    def mid(self, name):
        return self.by_name[name]

    def mname(self, member):
        info = self.cast.get(member)
        return info.get("name") if info else ""

    def surface(self, member, width, height, matte):
        key = (member, width, height, matte)
        cached = self.images.get(key)
        if cached:
            return cached
        info = self.cast.get(member)
        if not info or not info.get("file"):
            return None
        path = os.path.join(EXTRACTED, "sprites", info["file"])
        if info.get("alpha"):
            image = pygame.image.load(path).convert_alpha()
        else:
            image = pygame.image.load(path).convert()
        if info.get("yellow"):
            image = green_pixels_to_yellow(image)
        reg = (info.get("regX") or 0, info.get("regY") or 0)
        native = image.get_size()
        if width and height and (width, height) != native and width > 0 and height > 0:
            image = pygame.transform.scale(image, (width, height))
            reg = (reg[0] * width / native[0], reg[1] * height / native[1])
        if matte and not info.get("alpha"):
            image.set_colorkey(WHITE)
        self.images[key] = (image, reg)
        return self.images[key]

    def sound(self, name):
        clip = self.sounds.get(name)
        if clip and self.channel:
            self.channel.play(clip)

    def sound_busy(self):
        return bool(self.channel and self.channel.get_busy())

    def run(self):
        while self.alive:
            dt = self.clock.tick(TICK_HZ)
            self.ticks += 1
            self.handle_events()
            if self.mode == "score":
                self.score_acc += dt
                while self.score_acc >= 1000 / SCORE_FPS:
                    self.score_acc -= 1000 / SCORE_FPS
                    self.advance_score()
                    if self.mode != "score":
                        break
            elif self.mode == "fight":
                self.tick_fight()
            elif self.mode == "adventure":
                self.tick_adventure()
            self.draw()
            pygame.display.flip()
        pygame.quit()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.alive = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if self.mode == "menu":
                    if self.menu_page != "main":
                        self.menu_page = "main"
                    else:
                        self.alive = False
                else:
                    self.enter_menu()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                self.enter_menu()
            elif self.mode == "menu" and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.on_menu_click(event.pos)
            elif self.mode == "card" and event.type == pygame.MOUSEBUTTONDOWN:
                self.enter_menu()
            elif self.mode == "adventure" and not self.flourish:
                self.handle_adventure_event(event)
            elif self.mode == "fight" and not self.flourish:
                if self.pvp_battle:
                    self.handle_pvp_event(event)
                elif self.battle_demo and self.demo_join:
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.on_demo_mouse_down(to_play(event.pos))
                    elif self.demo_join == "red" and self.demo_hero:
                        if event.type == pygame.MOUSEMOTION:
                            self.on_mouse_move(to_play(event.pos))
                        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                            self.on_mouse_up(to_play(event.pos))
                    elif self.demo_join == "green" and self.demo_hero:
                        self.handle_demo_green_event(event)
                elif not self.battle_demo:
                    if event.type == pygame.MOUSEMOTION:
                        self.on_mouse_move(to_play(event.pos))
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.on_mouse_down(to_play(event.pos))
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self.on_mouse_up(to_play(event.pos))

    def enter_menu(self):
        self.mode = "menu"
        self.menu_page = "main"
        self.flourish = None
        self.drag = None
        self.hover = None
        self.battle_demo = False
        self.demo_join = None
        self.demo_hero = None
        self.pvp_battle = False
        self.pvp_green_active = None
        self.pvp_green_charge = False
        self.charge_held = False
        self.charge_held_mouse = False
        self._init_adventure_state()
        pygame.display.set_caption(f"Snowcraft {VERSION}")

    def start_game(self):
        self.battle_demo = False
        self.pvp_battle = False
        self.demo_join = None
        self.flourish = None
        self.drag = None
        self.hover = None
        self.dead_greens = 0
        self.dead_reds = 0
        if self.cheat_last:
            self.level_index = len(LEVELS) - 1
            self.goto_frame(LEVELS[-1]["loop"])
        else:
            self.level_index = 0
            self.mode = "score"
            self.frame_no = 1
            self.score_acc = 0
            pygame.display.set_caption(f"Snowcraft {VERSION}")

    def start_battle_demo(self, join=None):
        """AI vs AI brawl. join=None spectate, or 'red'/'green' to control one kid."""
        self.battle_demo = True
        self.pvp_battle = False
        self.demo_join = join
        self.demo_hero = None
        self.flourish = None
        self.drag = None
        self.hover = None
        self.dead_greens = 0
        self.dead_reds = 0
        self.level_index = len(LEVELS) - 1
        self.frame_no = LEVELS[-1]["loop"]
        self.menu_page = "main"
        self.enter_fight()

    def start_pvp_battle(self):
        """Two humans: 6 greens (arrows+Space, fixed aim) vs 6 reds (mouse)."""
        self.battle_demo = False
        self.pvp_battle = True
        self.demo_join = None
        self.demo_hero = None
        self.flourish = None
        self.drag = None
        self.hover = None
        self.dead_greens = 0
        self.dead_reds = 0
        self.pvp_green_charge = False
        self.level_index = len(LEVELS) - 1
        self.frame_no = LEVELS[-1]["loop"]
        self.menu_page = "main"
        self.enter_fight()

    def on_menu_click(self, pos):
        for name, rect in self.menu_rects.items():
            if not rect.collidepoint(pos):
                continue
            if self.menu_page == "main":
                if name == "team_red":
                    self.player_team = "red"
                elif name == "team_green":
                    self.player_team = "green"
                elif name == "start":
                    self.start_game()
                elif name == "battle_demo":
                    self.menu_page = "demo"
                elif name == "adventure":
                    self.menu_page = "adventure"
                elif name == "pvp_battle":
                    self.start_pvp_battle()
            elif self.menu_page == "demo":
                if name == "demo_spectate":
                    self.start_battle_demo(None)
                elif name == "demo_join_red":
                    self.start_battle_demo("red")
                elif name == "demo_join_green":
                    self.start_battle_demo("green")
                elif name == "back":
                    self.menu_page = "main"
            elif self.menu_page == "adventure":
                if name == "adv_1p":
                    self.start_adventure(coop=False)
                elif name == "adv_2p":
                    self.start_adventure(coop=True)
                elif name == "back":
                    self.menu_page = "main"
            return

    def restart(self):
        self.enter_menu()

    def advance_score(self):
        frame = self.frames.get(self.frame_no)
        if frame is None:
            self.enter_card()
            return
        script = frame.get("script") or ""
        if script == "Event Loop":
            self.enter_fight()
            return
        if script == "wait":
            self.enter_card()
            return
        if self.frame_no + 1 in self.frames:
            self.frame_no += 1
        else:
            self.enter_card()

    def enter_card(self):
        self.mode = "card"
        self.drag = None
        pygame.display.set_caption(f"Snowcraft {VERSION}")

    def alloc_channel(self):
        channel = self.next_channel
        self.next_channel += 1
        return channel

    def enter_fight(self):
        self.mode = "fight"
        level = LEVELS[min(self.level_index, len(LEVELS) - 1)]
        if self.pvp_battle:
            pygame.display.set_caption(f"Snowcraft {VERSION} — battle (PvP)")
        elif self.battle_demo:
            tag = f"join {self.demo_join}" if self.demo_join else "spectate"
            pygame.display.set_caption(f"Snowcraft {VERSION} — battle demo ({tag})")
        else:
            side = "green" if self.player_team == "green" else "red"
            pygame.display.set_caption(
                f"Snowcraft {VERSION} — {side} — level {self.level_index + 1}"
            )
        frame = self.frames[self.frame_no]
        self.actors = {}
        self.next_channel = 200
        for sprite in frame["sprites"]:
            # The holiday line stays on the ending card, not on the field.
            if self.mname(sprite["m"]) == "text":
                continue
            self.actors[sprite["ch"]] = self.make_actor(sprite)
        for channel in list(range(33, 36)) + list(range(40, 60)):
            self.actors.setdefault(channel, self.empty_actor(channel))
        self.greens = []
        self.reds = []
        self.balls = []
        self.dead_greens = 0
        self.dead_reds = 0
        self.drag = None
        self.hover = None
        self.goal = level["goal"]
        for channel, actor in list(self.actors.items()):
            if self.mname(actor["member"]) in ("", "nothing"):
                continue
            if 18 <= channel <= 29:
                actor.update(kind="green", team="green", move=random.randint(1, 8),
                             tempo=5, clock=self.ticks, hits=0, direction=(2, 1),
                             steps=0, power=0)
                self.greens.append(actor)
            elif 30 <= channel <= 32:
                actor.update(kind="red", team="red", move=0, tempo=5,
                             clock=self.ticks, hits=0, steps=0, power=0,
                             direction=(-2, -1))
                self.reds.append(actor)

        if self.pvp_battle:
            self.clear_score_fighters()
            self.goal = PVP_SLOTS
            while len(self.greens) < PVP_SLOTS:
                self.spawn_fighter("green")
            while len(self.reds) < PVP_SLOTS:
                self.spawn_fighter("red")
            for green in self.greens:
                green.update(ai=False, move=0)
                self.set_member(green, "G ready")
            for red in self.reds:
                red.update(ai=False, move=0)
                self.set_member(red, "R ready")
            self.layout_ai_side(self.greens, "left")
            self.layout_ai_side(self.reds, "right", reds_low=True)
            for unit in self.greens + self.reds:
                unit["hit_limit"] = 3
            self.pvp_green_active = self.greens[0] if self.greens else None
            if self.pvp_green_active:
                self.set_member(self.pvp_green_active, "G ready")
            self.refresh_battle_select_ring(self.pvp_green_active)
        elif self.battle_demo:
            # Blank score kids (and orphan shadows), then field two full AI armies.
            self.clear_score_fighters()
            self.goal = DEMO_ARMY
            while len(self.greens) < DEMO_ARMY:
                self.spawn_fighter("green")
            while len(self.reds) < DEMO_ARMY:
                self.spawn_fighter("red")
            self.layout_ai_side(self.greens, "left")
            # Reds sit further down so the lines actually meet.
            self.layout_ai_side(self.reds, "right", reds_low=True)
            for unit in self.greens + self.reds:
                unit["hit_limit"] = 3
            # Claim happens on click — no pre-picked hero.
            self.demo_hero = None
            self.clear_battle_select_ring()
        elif self.player_team == "red":
            # You: 3 reds. AI: goal greens (spawn extras beyond the score).
            while len(self.greens) < self.goal:
                self.spawn_fighter("green")
            self.layout_ai_side(self.greens, "left")
        else:
            # You: always the left-side trio. Later frames pack extra AI greens
            # into lower channels — hide those or they flicker on the field.
            self.setup_green_player_side()
            while len(self.reds) < self.goal:
                self.spawn_fighter("red")
            for red in self.reds:
                red.update(move=random.randint(1, 8), direction=(-2, -1), ai=True)
                if self.mname(red["member"]) not in ("", "nothing"):
                    self.set_member(red, "R ready")
            self.layout_ai_side(self.reds, "right")

        for channel in range(40, 60):
            actor = self.actors[channel]
            actor.update(kind="ball", team="green" if channel < 50 else "red",
                         clock=self.ticks, range=0, vx=0, vy=0)
            self.balls.append(actor)

    def claim_demo_unit(self, unit):
        """Player touched a kid — it's theirs now; AI leaves it alone."""
        if not unit or self.mname(unit["member"]) == "nothing":
            return False
        want = self.demo_join
        if want == "red" and unit.get("team") != "red":
            return False
        if want == "green" and unit.get("team") != "green":
            return False
        if self.demo_hero and self.demo_hero is not unit:
            self.demo_hero["ai"] = True
            if self.mname(self.demo_hero["member"]) not in ("", "nothing"):
                ready = "R ready" if self.demo_hero.get("team") == "red" else "G ready"
                if self.demo_hero["member"] < self.player_hit_floor():
                    self.set_member(self.demo_hero, ready)
        self.demo_hero = unit
        unit["ai"] = False
        self.refresh_battle_select_ring(unit)
        return True

    def clear_battle_select_ring(self):
        ring = self.actors.get(35)
        if ring:
            self.set_member(ring, "nothing")

    def refresh_battle_select_ring(self, unit):
        """Same cyan feet circle as classic R pop, for the active battle kid."""
        ring = self.actors.get(35)
        if not ring:
            return
        if not unit or self.mname(unit["member"]) == "nothing":
            self.set_member(ring, "nothing")
            return
        self.set_member(ring, "select ring")
        ring["x"] = unit["x"]
        ring["y"] = unit["y"]
        # Draw above army channels so the cyan ring stays visible.
        ring["ch"] = 9999

    def clear_score_fighters(self):
        """Remove every score-placed kid so demo armies start clean."""
        for actor in list(self.greens) + list(self.reds):
            self.set_member(actor, "nothing")
            shadow = self.shadow_of(actor)
            if shadow:
                self.set_member(shadow, "nothing")
        self.greens = []
        self.reds = []
        for channel in range(3, 18):
            actor = self.actors.get(channel)
            if actor and self.mname(actor["member"]) == "shadow":
                self.set_member(actor, "nothing")

    def setup_green_player_side(self):
        """Keep exactly 3 controllable greens on the left; blank every other green."""
        # Classic left spawn from the first fight frame.
        left_slots = ((176, 49), (73, 46), (71, 108))
        # Prefer the original trio channels (27–29); they exist on every fight loop.
        preferred = [self.actors[ch] for ch in (27, 28, 29) if ch in self.actors]
        if len(preferred) >= PLAYER_SLOTS:
            keep = preferred[:PLAYER_SLOTS]
        else:
            keep = sorted(self.greens, key=lambda g: (g["x"], g["y"]))[:PLAYER_SLOTS]
        keep_ids = {g["ch"] for g in keep}
        for actor in list(self.greens):
            if actor["ch"] in keep_ids:
                continue
            self.set_member(actor, "nothing")
            shadow = self.shadow_of(actor)
            if shadow:
                self.set_member(shadow, "nothing")
        self.greens = []
        for green, (x, y) in zip(keep, left_slots):
            green.update(
                kind="green", team="green", move=0, tempo=5, clock=self.ticks,
                hits=0, direction=(2, 1), steps=0, power=0, ai=False,
                x=x, y=y,
            )
            self.set_member(green, "G ready")
            shadow = self.shadow_of(green)
            if shadow:
                self.set_member(shadow, "shadow")
                shadow["x"] = x
                shadow["y"] = y
            self.sync_shadow(green)
            self.greens.append(green)
        # Blank orphan green shadows left behind by later score layouts.
        kept_shadows = {id(self.shadow_of(g)) for g in self.greens if self.shadow_of(g)}
        for channel in range(3, 15):
            actor = self.actors.get(channel)
            if not actor or id(actor) in kept_shadows:
                continue
            if self.mname(actor["member"]) == "shadow":
                self.set_member(actor, "nothing")

    def layout_ai_side(self, units, side, reds_low=False):
        """Staggered ranks in one half of the field so big waves stay readable."""
        n = len(units)
        if n == 0:
            return
        if n <= 3:
            cols = n
        elif n <= 10:
            cols = 3
        elif n <= 18:
            cols = 4
        elif n <= 28:
            cols = 5
        else:
            cols = 6
        rows = (n + cols - 1) // cols
        if side == "right":
            x_right = PLAY_W - 36
            x_left = int(PLAY_W * 0.55)
            # Demo/PvP: park reds lower so they face greens instead of mirroring high.
            if reds_low:
                y_top, y_bot = int(PLAY_H * 0.48), PLAY_H - 28
            else:
                y_top, y_bot = 36, PLAY_H - 36
        else:
            x_left = 36
            x_right = int(PLAY_W * 0.45)
            y_top, y_bot = 36, int(PLAY_H * 0.62)
        x_span = x_right - x_left
        y_span = y_bot - y_top
        for i, unit in enumerate(units):
            col = i % cols
            row = i // cols
            if cols == 1:
                x = (x_left + x_right) / 2
            else:
                x = x_right - col * (x_span / (cols - 1)) if side == "right" else \
                    x_left + col * (x_span / (cols - 1))
            if rows == 1:
                y = (y_top + y_bot) / 2
            else:
                y = y_top + row * (y_span / (rows - 1))
            # Slight diagonal stagger, same idea as the original packed frames.
            y += (col - (cols - 1) / 2) * 6
            x += (row - (rows - 1) / 2) * (-4 if side == "right" else 4)
            unit["x"] = int(max(x_left, min(x_right, x)))
            unit["y"] = int(max(y_top, min(y_bot, y)))
            self.sync_shadow(unit)

    def nearest_foe(self, unit):
        foes = self.reds if unit.get("team") == "green" else self.greens
        living = [f for f in foes if self.mname(f["member"]) != "nothing"]
        if not living:
            return None
        return min(
            living,
            key=lambda f: (f["x"] - unit["x"]) ** 2 + (f["y"] - unit["y"]) ** 2,
        )

    def spawn_fighter(self, team):
        """Extra AI kid when the score does not field enough for this level."""
        # Shadow channel must be lower so it draws under the kid.
        sh = self.alloc_channel()
        ch = self.alloc_channel()
        fighter = self.empty_actor(ch)
        shadow = self.empty_actor(sh)
        # Position is finalized by layout_ai_side; seed a side-appropriate spot.
        if team == "green":
            self.set_member(fighter, "G ready")
            fighter.update(
                kind="green", team="green", ai=True,
                x=80, y=120, move=random.randint(1, 8), tempo=5,
                clock=self.ticks, hits=0, direction=(2, 1), steps=0, power=0,
            )
            self.greens.append(fighter)
        else:
            self.set_member(fighter, "R ready")
            fighter.update(
                kind="red", team="red", ai=True,
                x=520, y=200, move=random.randint(1, 8), tempo=5,
                clock=self.ticks, hits=0, direction=(-2, -1), steps=0, power=0,
            )
            self.reds.append(fighter)
        self.set_member(shadow, "shadow")
        shadow["x"] = fighter["x"]
        shadow["y"] = fighter["y"]
        fighter["shadow"] = shadow
        self.actors[ch] = fighter
        self.actors[sh] = shadow
        return fighter

    def make_actor(self, sprite):
        return {
            "ch": sprite["ch"],
            "member": sprite["m"],
            "x": sprite["x"],
            "y": sprite["y"],
            "w": sprite["w"],
            "h": sprite["h"],
            "ink": sprite.get("ink", 8),
        }

    def empty_actor(self, channel):
        return {
            "ch": channel, "member": self.nothing, "x": 0, "y": 0,
            "w": 0, "h": 0, "ink": 8,
        }

    def set_member(self, actor, name):
        member = self.mid(name)
        info = self.cast[member]
        actor["member"] = member
        actor["w"] = info.get("width") or actor["w"]
        actor["h"] = info.get("height") or actor["h"]
        actor["ink"] = 0 if name in ("ground",) else 8

    def set_member_num(self, actor, member):
        info = self.cast.get(member)
        if not info:
            actor["member"] = self.nothing
            return
        actor["member"] = member
        if info.get("width"):
            actor["w"] = info["width"]
            actor["h"] = info["height"]

    def shadow_of(self, actor):
        if "shadow" in actor:
            return actor["shadow"]
        return self.actors.get(actor["ch"] - 15)

    def player_units(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return self.reds
        if self.battle_demo and self.demo_join == "green":
            return [self.demo_hero] if self.demo_hero else []
        return self.reds if self.player_team == "red" else self.greens

    def ai_units(self):
        return self.greens if self.player_team == "red" else self.reds

    def unit_under(self, pos):
        found = None
        floor = self.player_hit_floor()
        units = self.player_units()
        if self.battle_demo and self.demo_join == "red" and self.demo_hero:
            units = [self.demo_hero]
        for unit in units:
            if unit["member"] >= floor:
                continue
            if self.mname(unit["member"]) == "nothing":
                continue
            rect = self.rect_of(unit)
            if rect and rect.collidepoint(pos):
                found = unit
        return found

    def demo_unit_under(self, pos):
        units = self.reds if self.demo_join == "red" else self.greens
        found = None
        for unit in units:
            if self.mname(unit["member"]) == "nothing":
                continue
            rect = self.rect_of(unit)
            if rect and rect.collidepoint(pos):
                found = unit
        return found

    def on_demo_mouse_down(self, pos):
        unit = self.demo_unit_under(pos)
        if not unit:
            return
        # First touch (or retouch) claims that kid from the AI.
        if unit is not self.demo_hero:
            self.claim_demo_unit(unit)
            if self.demo_join == "green":
                return
        if self.demo_join != "red" or unit is not self.demo_hero:
            return
        if unit["member"] >= self.m_rhit:
            return
        self.drag = unit
        unit["off"] = (pos[0] - unit["x"], pos[1] - unit["y"])
        unit["power_time"] = self.ticks
        unit["power"] = 0
        self.set_member(unit, "R cock")
        self.show_aim(unit, "R cock", "power 0")

    def green_is_ai(self):
        if self.pvp_battle:
            return False
        if self.battle_demo:
            return True
        return self.player_team != "green"

    def red_is_ai(self):
        if self.pvp_battle:
            return False
        if self.battle_demo:
            return True
        return self.player_team != "red"

    def is_demo_hero(self, unit):
        return self.battle_demo and self.demo_hero is not None and unit is self.demo_hero

    def sync_shadow(self, actor):
        shadow = self.shadow_of(actor)
        if not shadow:
            return
        if self.mname(shadow["member"]) not in ("shadow",):
            return
        shadow["x"] = actor["x"]
        shadow["y"] = actor["y"]

    def rect_of(self, actor):
        drawn = self.surface(actor["member"], actor["w"], actor["h"], False)
        if not drawn or self.mname(actor["member"]) in ("", "nothing"):
            return None
        _image, reg = drawn
        return pygame.Rect(actor["x"] - reg[0], actor["y"] - reg[1], actor["w"], actor["h"])

    def tick_fight(self):
        if self.flourish:
            kind, until = self.flourish
            if self.ticks >= until and not self.sound_busy():
                self.flourish = None
                if kind in ("demo", "adventure"):
                    self.enter_menu()
                elif kind == "win":
                    self.goto_next_level()
                else:
                    self.goto_frame(40)
            return
        for green in list(self.greens):
            self.tick_green(green)
        for red in list(self.reds):
            self.tick_red(red)
        if self.drag and (self.pvp_battle or not self.battle_demo or self.demo_join == "red"):
            self.drag_unit(self.drag, to_play(pygame.mouse.get_pos()))
        if self.pvp_battle:
            self.update_pvp_green()
        elif self.battle_demo and self.demo_join == "green" and self.demo_hero:
            self.update_demo_green()
        if self.battle_demo and self.demo_hero:
            self.refresh_battle_select_ring(self.demo_hero)
        for ball in self.balls:
            self.tick_ball(ball)
        if self.pvp_battle:
            if self.dead_greens >= self.goal:
                self.begin_demo_end("red")
            elif self.dead_reds >= self.goal:
                self.begin_demo_end("green")
            return
        if self.battle_demo:
            if self.dead_greens >= self.goal:
                self.begin_demo_end("red")
            elif self.dead_reds >= self.goal:
                self.begin_demo_end("green")
            return
        dead_players = self.dead_reds if self.player_team == "red" else self.dead_greens
        dead_ai = self.dead_greens if self.player_team == "red" else self.dead_reds
        if self.player_units() and dead_players >= len(self.player_units()):
            self.begin_lose()
        elif dead_ai >= self.goal:
            self.begin_win()

    def team_pose(self, unit, green_name):
        """Map 'G ready' → 'Y ready' for yellow adventure boss."""
        if unit.get("team") != "yellow":
            return green_name
        return "Y" + green_name[1:]

    def logic_name(self, member):
        name = self.mname(member)
        if name.startswith("Y"):
            return "G" + name[1:]
        return name

    def tick_green(self, green):
        if self.mname(green["member"]) == "nothing":
            return
        if self.ticks <= green["clock"] + green["tempo"]:
            return
        if green["move"] > 0:
            green["move"] -= 1
        self.sync_shadow(green)
        green["clock"] = self.ticks
        name = self.logic_name(green["member"])
        if self.is_demo_hero(green) or (self.pvp_battle and green is self.pvp_green_active):
            # Human-controlled green: only resolve hits / recover frames here.
            player = True
        else:
            player = not self.green_is_ai()
        if self.mode == "adventure":
            self.tick_green_adventure(green, name)
            return
        if name == "G ready" and not player:
            roll = random.randint(1, 10)
            if roll == 1:
                green["move"] = random.randint(1, 99)
                self.set_member(green, self.team_pose(green, "G Walk V1"))
                green["direction"] = (2, 1) if random.randint(1, 2) == 2 else (-2, -1)
            elif roll == 2:
                green["move"] = 5
                self.set_member(green, self.team_pose(green, "G Walk H1"))
                green["direction"] = (1, 2) if random.randint(1, 2) == 2 else (-1, -2)
            elif roll in (3, 4):
                green["move"] = 5
                self.set_member(green, self.team_pose(green, "G windup"))
        elif name == "G windup" and not player:
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G cock"))
                green["move"] = random.randint(1, 10) + 5
        elif name == "G cock" and not player:
            if green["move"] == 0:
                self.green_throw(green)
        elif name == "G toss":
            if green["move"] == 0 and self.drag is not green:
                self.set_member(green, self.team_pose(green, "G ready"))
                if player:
                    self.hide_aim()
        elif name == "G Walk H1" and not player:
            self.step_green(green, "G Walk H2", "G ready")
        elif name == "G Walk H2" and not player:
            self.step_green(green, "G Walk H1", "G ready")
        elif name == "G Walk V1" and not player:
            self.step_green(green, "G Walk V2", "G windup")
        elif name == "G Walk V2" and not player:
            self.step_green(green, "G Walk V1", "G windup")
        elif name == "G Hit":
            green["move"] = 1
            self.set_member(green, self.team_pose(green, "G Hit2"))
        elif name == "G Hit2":
            if green["move"] == 0:
                self.resolve_green_hit(green)
        elif name == "G down":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G ow"))
                shadow = self.shadow_of(green)
                if shadow:
                    self.set_member(shadow, "shadow")
                    shadow["x"] = green["x"]
                    shadow["y"] = green["y"]
                green["move"] = 5
        elif name == "G ow":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G recover"))
                green["move"] = 5
        elif name == "G recover":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G ready"))

    def resolve_red_hit(self, red):
        """Classic: 2 hits kill. Battle / 1vs1: 3 hits like green (daze → knock → die)."""
        red["hits"] = red.get("hits", 0) + 1
        limit = red.get("hit_limit", 2)
        if red["hits"] >= limit:
            self.sound("Ahhhh!")
            shadow = self.shadow_of(red)
            if shadow:
                shadow["x"] = red["x"]
                shadow["y"] = red["y"]
                self.set_member(shadow, "R dead")
            self.set_member(red, "nothing")
            self.hide_aim()
            self.dead_reds += 1
            if self.drag and self.drag["ch"] == red["ch"]:
                self.drag = None
            if self.demo_hero is red:
                self.demo_hero = None
                self.clear_battle_select_ring()
            return
        if red["hits"] == 1:
            self.sound("bird_tweets")
            self.set_member(red, "R daze1")
            red["steps"] = 25
            red["move"] = 3
            return
        # Intermediate knock (battle 3-hit only): fall briefly, then stand.
        self.sound("Ahhhh!")
        red["battle_getup"] = True
        red["move"] = 14
        self.set_member(red, "R hit2")
        self.hide_aim()
        if self.drag and self.drag["ch"] == red["ch"]:
            self.drag = None

    def resolve_green_hit(self, green):
        green["hits"] += 1
        limit = green.get("hit_limit", 3)
        if green["hits"] >= limit:
            self.sound(f"kids{random.randint(1, 3)}")
            shadow = self.shadow_of(green)
            if shadow:
                shadow["x"] = green["x"]
                shadow["y"] = green["y"]
                if green.get("team") == "yellow":
                    self.set_member(shadow, "Y dead")
                else:
                    corpse = self.mid("G down") + random.randint(1, 3)
                    self.set_member_num(shadow, corpse)
            self.set_member(green, "nothing")
            self.hide_aim()
            self.dead_greens += 1
            if self.mode == "adventure":
                self.adv_kills += 1
            if self.drag and self.drag["ch"] == green["ch"]:
                self.drag = None
            if self.demo_hero is green:
                self.demo_hero = None
                self.clear_battle_select_ring()
            if self.pvp_green_active is green:
                self.pvp_green_active = None
                self.clear_battle_select_ring()
                self.cycle_pvp_green(1)
        elif green["hits"] % 2 == 1:
            green["move"] = 10
            self.set_member(green, self.team_pose(green, "G ow"))
        else:
            self.sound("hit2")
            green["move"] = 25
            self.set_member(green, self.team_pose(green, "G down"))
            shadow = self.shadow_of(green)
            if shadow:
                self.set_member(shadow, "nothing")

    def step_green(self, green, next_pose, done_pose):
        if green["move"] == 0:
            self.set_member(green, self.team_pose(green, done_pose))
            if done_pose == "G windup":
                green["move"] = 5
            return
        self.set_member(green, self.team_pose(green, next_pose))
        if self.battle_demo:
            foe = self.nearest_foe(green)
            if foe:
                dx = foe["x"] - green["x"]
                dy = foe["y"] - green["y"]
                green["direction"] = (
                    2 if dx >= 0 else -2,
                    2 if dy >= 0 else -2,
                )
        elif self.mode != "adventure":
            if green["x"] < 40:
                green["direction"] = (4, 1)
            if green["y"] < 40:
                green["direction"] = (1, 4)
        green["x"] += green["direction"][0]
        green["y"] += green["direction"][1]
        if self.mode == "adventure":
            green["x"] = max(40, min(ADV_WORLD_W - 40, green["x"]))
            green["y"] = max(40, min(ADV_WORLD_H - 40, green["y"]))
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G windup"))
                green["move"] = 5
            elif not self.sound_busy():
                self.sound("step")
            return
        green["x"] = max(20, min(PLAY_W - 20, green["x"]))
        green["y"] = max(20, min(PLAY_H - 20, green["y"]))
        if self.battle_demo:
            foe = self.nearest_foe(green)
            if foe and (foe["x"] - green["x"]) ** 2 + (foe["y"] - green["y"]) ** 2 < 110 ** 2:
                self.set_member(green, self.team_pose(green, "G windup"))
                green["move"] = 5
            elif not self.sound_busy():
                self.sound("step")
            return
        if green["x"] > front_line(green["y"]):
            self.set_member(green, self.team_pose(green, "G windup"))
            green["move"] = 5
        elif not self.sound_busy():
            self.sound("step")

    def green_throw(self, green):
        slot = self.free_ball(40, 49)
        if slot is None:
            return
        power = random.randint(1, 4) + 4
        self.set_member(green, self.team_pose(green, "G toss"))
        green["move"] = 5
        if self.mode == "adventure":
            targets = [u for u in self.reds if u.get("hero") and self.mname(u["member"]) != "nothing"]
            target = min(
                targets,
                key=lambda h: (h["x"] - green["x"]) ** 2 + (h["y"] - green["y"]) ** 2,
            ) if targets else self.hero
            if target:
                dx = target["x"] - green["x"]
                dy = target["y"] - green["y"]
                length = max(1.0, (dx * dx + dy * dy) ** 0.5)
                vx = int(dx / length * (12 + power * 0.8))
                vy = int(dy / length * (12 + power * 0.8))
                self.launch(slot, green["x"], green["y"], power, vx, vy)
                return
        if self.battle_demo:
            foe = self.nearest_foe(green)
            if foe:
                dx = foe["x"] - green["x"]
                dy = foe["y"] - green["y"]
                length = max(1.0, (dx * dx + dy * dy) ** 0.5)
                vx = int(dx / length * (14 + power))
                vy = int(dy / length * (10 + power * 0.6))
                self.launch(slot, green["x"], green["y"], power, vx, vy)
                return
        self.launch(slot, green["x"], green["y"], power, 20, 10)

    def tick_red(self, red):
        if self.mname(red["member"]) == "nothing":
            return
        if self.ticks <= red["clock"] + red["tempo"]:
            return
        if red["move"] > 0:
            red["move"] -= 1
        self.sync_shadow(red)
        red["clock"] = self.ticks
        name = self.mname(red["member"])
        ai = (
            self.red_is_ai()
            and not self.is_demo_hero(red)
            and not (self.mode == "adventure" and red.get("hero"))
            and not self.pvp_battle
        )
        if name == "R hit":
            self.set_member(red, "R hit2")
        elif name == "R hit2":
            if red.get("adventure_getup") or red.get("battle_getup"):
                if red["move"] == 0:
                    red["adventure_getup"] = False
                    red["battle_getup"] = False
                    self.set_member(red, "R ready")
                return
            if red["move"] == 0:
                if self.mode == "adventure" and red.get("hero"):
                    self.resolve_hero_hit(red)
                else:
                    self.resolve_red_hit(red)
        elif name == "R daze1":
            self.set_member(red, "R daze2")
        elif name == "R daze2":
            self.set_member(red, "R daze3")
        elif name == "R daze3":
            red["steps"] -= 1
            self.set_member(red, "R ready" if red["steps"] <= 0 else "R daze1")
        elif name == "R ready" and ai:
            roll = random.randint(1, 10)
            if roll == 1:
                red["move"] = random.randint(1, 99)
                self.set_member(red, "R Auto walk_1")
                red["direction"] = (-2, -1) if random.randint(1, 2) == 2 else (2, 1)
            elif roll == 2:
                red["move"] = 5
                self.set_member(red, "R Auto walk_1")
                red["direction"] = (-1, -2) if random.randint(1, 2) == 2 else (1, 2)
            elif roll in (3, 4):
                red["move"] = 5
                self.set_member(red, "R cock")
                red["move"] = random.randint(1, 10) + 5
        elif name == "R cock" and ai:
            if red["move"] == 0:
                self.red_ai_throw(red)
        elif name.startswith("R Auto walk") and ai:
            self.step_red_ai(red)
        elif name == "R toss" and self.drag is not red:
            if red["move"] == 0:
                self.set_member(red, "R ready")
                self.hide_aim()

    def step_red_ai(self, red):
        if red["move"] == 0:
            self.set_member(red, "R ready")
            return
        nxt = "R Auto walk_2" if self.mname(red["member"]) == "R Auto walk_1" else "R Auto walk_1"
        self.set_member(red, nxt)
        if self.battle_demo:
            foe = self.nearest_foe(red)
            if foe:
                dx = foe["x"] - red["x"]
                dy = foe["y"] - red["y"]
                red["direction"] = (
                    -2 if dx < 0 else 2,
                    -2 if dy < 0 else 2,
                )
        else:
            if red["x"] > PLAY_W - 40:
                red["direction"] = (-4, -1)
            if red["y"] > PLAY_H - 40:
                red["direction"] = (-1, -4)
            if red["y"] < 40:
                red["direction"] = (-1, 4)
        red["x"] += red["direction"][0]
        red["y"] += red["direction"][1]
        red["x"] = max(20, min(PLAY_W - 20, red["x"]))
        red["y"] = max(20, min(PLAY_H - 20, red["y"]))
        if self.battle_demo:
            foe = self.nearest_foe(red)
            if foe and (foe["x"] - red["x"]) ** 2 + (foe["y"] - red["y"]) ** 2 < 110 ** 2:
                self.set_member(red, "R cock")
                red["move"] = random.randint(1, 10) + 5
            elif not self.sound_busy():
                self.sound("step")
            return
        if red["x"] < front_line(red["y"]):
            self.set_member(red, "R cock")
            red["move"] = random.randint(1, 10) + 5
        elif not self.sound_busy():
            self.sound("step")

    def red_ai_throw(self, red):
        slot = self.free_ball(50, 59)
        if slot is None:
            return
        power = random.randint(1, 4) + 4
        self.set_member(red, "R toss")
        red["move"] = 5
        if self.battle_demo:
            foe = self.nearest_foe(red)
            if foe:
                dx = foe["x"] - red["x"]
                dy = foe["y"] - red["y"]
                length = max(1.0, (dx * dx + dy * dy) ** 0.5)
                vx = int(dx / length * (14 + power))
                vy = int(dy / length * (10 + power * 0.6))
                self.launch(slot, red["x"], red["y"], power, vx, vy)
                return
        self.launch(slot, red["x"], red["y"], power, -20, -10)

    def tick_ball(self, ball):
        if self.mname(ball["member"]) in ("", "nothing"):
            return
        if self.ticks <= ball["clock"] + 2:
            return
        ball["clock"] = self.ticks
        name = self.mname(ball["member"])
        if name.startswith("sb"):
            try:
                power = int(name.split()[-1])
            except ValueError:
                power = 0
            ball["range"] = power * 2
            self.set_member(ball, "snowball")
            self.sound("Whoosh" if ball["range"] == 16 else "Whoosh Percusive")
        elif name == "snowball":
            ball["x"] += ball["vx"]
            ball["y"] += ball["vy"]
            ball["range"] -= 1
            if ball["range"] > 0:
                self.snowball_hit(ball)
            else:
                self.set_member(ball, "drop")
        elif name == "drop":
            ball["x"] += ball["vx"] // 2
            ball["y"] += ball["vy"] // 2
            self.set_member_num(ball, ball["member"] + 1)
        elif name == "splat":
            if not self.sound_busy():
                self.sound("splat")
            self.set_member_num(ball, ball["member"] + 1)
        elif name == "melt":
            self.set_member_num(ball, ball["member"] + 1)

    def snowball_hit(self, ball):
        if ball["ch"] >= 50:
            # Player / red throws — hit greens (and yellow boss).
            ban = ("nothing", "G down", "G dead", "Y down", "Y dead")
            targets = []
            for g in self.greens:
                raw = self.mname(g["member"])
                if raw in ban:
                    continue
                logic = self.logic_name(g["member"])
                if logic in ("G down", "G dead"):
                    continue
                if self.mode != "adventure":
                    if g["member"] > self.m_grecover and g.get("team") != "yellow":
                        continue
                targets.append(g)
        else:
            targets = [r for r in self.reds if self.mname(r["member"]) not in ("nothing", "R dead")]
        mine = self.rect_of(ball)
        if not mine:
            return
        for target in targets:
            if self.mode == "adventure" and target.get("hero"):
                if target is self.hero_mouse and self.ticks < self.invuln_until_mouse:
                    continue
                if target is not self.hero_mouse and self.ticks < self.invuln_until:
                    continue
            rect = self.rect_of(target)
            if rect and mine.colliderect(rect):
                if ball["ch"] >= 50:
                    self.set_member(target, self.team_pose(target, "G Hit"))
                else:
                    self.set_member(target, "R hit")
                    if self.mode == "adventure" and target.get("hero"):
                        if target is self.hero_mouse:
                            self.charge_held_mouse = False
                        else:
                            self.charge_held = False
                            self.hide_aim()
                self.hide_aim()
                if self.drag and self.drag["ch"] == target["ch"]:
                    self.drag = None
                self.set_member(ball, "nothing")
                self.sound("hit1")
                return

    def free_ball(self, start, end):
        for channel in range(start, end + 1):
            actor = self.actors.get(channel)
            if actor and self.mname(actor["member"]) in ("", "nothing"):
                return actor
        return None

    def launch(self, ball, x, y, power, vx, vy):
        self.set_member(ball, f"sb {power}")
        ball["x"] = x
        ball["y"] = y
        ball["vx"] = vx
        ball["vy"] = vy
        ball["range"] = 0
        ball["clock"] = self.ticks

    def player_hit_floor(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return self.m_rhit
        if self.battle_demo and self.demo_join == "green":
            return self.m_ghit
        return self.m_rhit if self.player_team == "red" else self.m_ghit

    def ready_pose(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return "R ready"
        return "R ready" if self.player_team == "red" else "G ready"

    def hover_pose(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return "R pop"
        return "R pop" if self.player_team == "red" else "G ready"

    def cock_pose(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return "R cock"
        return "R cock" if self.player_team == "red" else "G cock"

    def toss_pose(self):
        if self.pvp_battle or (self.battle_demo and self.demo_join == "red"):
            return "R toss"
        return "R toss" if self.player_team == "red" else "G toss"

    def on_mouse_move(self, pos):
        if self.drag:
            self.drag_unit(self.drag, pos)
            return
        unit = self.unit_under(pos)
        if unit is self.hover:
            return
        if self.hover and self.hover["member"] < self.player_hit_floor():
            self.set_member(self.hover, self.ready_pose())
            self.hide_aim()
        self.hover = unit
        if unit:
            pose = self.hover_pose()
            self.set_member(unit, pose)
            self.show_aim(unit, pose, "power 0")

    def on_mouse_down(self, pos):
        unit = self.hover or self.unit_under(pos)
        if not unit or unit["member"] >= self.player_hit_floor():
            return
        self.drag = unit
        unit["off"] = (pos[0] - unit["x"], pos[1] - unit["y"])
        unit["power_time"] = self.ticks
        unit["power"] = 0
        pose = self.cock_pose()
        self.set_member(unit, pose)
        self.show_aim(unit, pose, "power 0")

    def on_mouse_up(self, pos):
        unit = self.drag
        self.drag = None
        if not unit or self.mname(unit["member"]) == "nothing":
            return
        self.drag_unit(unit, pos)
        if unit["member"] >= self.player_hit_floor():
            return
        controlling_red = (
            self.pvp_battle
            or (self.battle_demo and self.demo_join == "red")
            or self.player_team == "red"
        )
        if controlling_red:
            slot = self.free_ball(50, 59)
            vx, vy = -20, -10
        else:
            slot = self.free_ball(40, 49)
            vx, vy = 20, 10
        if slot is None:
            self.set_member(unit, self.ready_pose())
            self.hide_aim()
            return
        power = unit.get("power", 0)
        self.set_member(unit, self.toss_pose())
        unit["move"] = 4
        self.show_aim(unit, self.toss_pose(), None)
        self.launch(slot, unit["x"], unit["y"], power, vx, vy)

    def drag_unit(self, unit, pos):
        off = unit.get("off", (0, 0))
        unit["x"] = pos[0] - off[0]
        unit["y"] = pos[1] - off[1]
        limit = front_line(unit["y"])
        controlling_red = (
            self.pvp_battle
            or (self.battle_demo and self.demo_join == "red")
            or self.player_team == "red"
        )
        if controlling_red:
            if unit["x"] < limit:
                unit["x"] = limit
        else:
            if unit["x"] > limit:
                unit["x"] = limit
        unit["x"] = max(40, min(PLAY_W - 20, unit["x"]))
        unit["y"] = max(16, min(PLAY_H - 16, unit["y"]))
        held = max(0, (self.ticks - unit.get("power_time", self.ticks)) // 5)
        unit["power"] = min(8, held)
        self.sync_shadow(unit)
        self.show_aim(unit, self.cock_pose(), f"power {unit['power']}")

    def show_aim(self, unit, pose, meter):
        overlay = self.actors.get(33)
        meter_actor = self.actors.get(34)
        if overlay:
            # Adventure already draws the hero — pose overlay would double him.
            if self.mode == "adventure" or not pose:
                self.set_member(overlay, "nothing")
            else:
                self.set_member(overlay, pose)
                overlay["x"] = unit["x"]
                overlay["y"] = unit["y"]
        if meter_actor:
            if meter:
                self.set_member(meter_actor, meter)
                meter_actor["x"] = unit["x"]
                meter_actor["y"] = unit["y"]
            else:
                self.set_member(meter_actor, "nothing")

    def hide_aim(self):
        for channel in (33, 34):
            actor = self.actors.get(channel)
            if actor:
                self.set_member(actor, "nothing")

    def begin_win(self):
        if self.player_team == "red":
            for red in self.reds:
                if self.mname(red["member"]) != "nothing":
                    self.set_member(red, "R rest")
        else:
            yea = self.mid("G yea")
            for green in self.greens:
                if self.mname(green["member"]) != "nothing":
                    self.set_member_num(green, yea + random.randint(0, 2))
        self.sound("ugly")
        self.flourish = ("win", self.ticks + TICK_HZ)
        self.drag = None
        self.hide_aim()

    def begin_lose(self):
        self.sound("laugh")
        if self.player_team == "red":
            yea = self.mid("G yea")
            for green in self.greens:
                if self.mname(green["member"]) != "nothing":
                    self.set_member_num(green, yea + random.randint(0, 2))
        else:
            for red in self.reds:
                if self.mname(red["member"]) != "nothing":
                    self.set_member(red, "R rest")
        self.flourish = ("lose", self.ticks + TICK_HZ)
        self.drag = None
        self.hide_aim()

    def begin_demo_end(self, winner):
        if winner == "green":
            yea = self.mid("G yea")
            for green in self.greens:
                if self.mname(green["member"]) != "nothing":
                    self.set_member_num(green, yea + random.randint(0, 2))
            self.sound("ugly")
        else:
            for red in self.reds:
                if self.mname(red["member"]) != "nothing":
                    self.set_member(red, "R rest")
            self.sound("laugh")
        self.flourish = ("demo", self.ticks + TICK_HZ)
        self.drag = None
        self.hide_aim()

    def goto_next_level(self):
        level = LEVELS[self.level_index]
        self.level_index += 1
        if level["label"] is None or self.level_index >= len(LEVELS):
            self.goto_frame(40)
            return
        self.goto_frame(level["label"])

    def goto_frame(self, number):
        self.mode = "score"
        self.frame_no = number
        self.score_acc = 0
        self.flourish = None

    def score_hides_sprite(self, sprite):
        """While playing green, skip AI greens that the score sneakily adds mid-intro."""
        if self.player_team != "green" or self.mode == "fight":
            return False
        ch = sprite.get("ch")
        if ch is None:
            return False
        # Keep the classic left trio (27–29) and their shadows (12–14).
        if ch in (27, 28, 29, 12, 13, 14):
            return False
        if 18 <= ch <= 29:
            return True
        if 3 <= ch <= 11:
            return True
        return False

    def draw(self):
        if self.mode == "adventure":
            # Full snow fill — don't keep the fight card / backdrop frame behind it.
            self.draw_adventure()
            return
        self.screen.blit(self.backdrop, (0, 0))
        if self.mode == "menu":
            self.draw_menu()
            return
        if self.mode == "fight":
            sprites = sorted(self.actors.values(), key=lambda actor: actor["ch"])
        else:
            frame = self.frames.get(self.frame_no)
            sprites = frame["sprites"] if frame else []
        for sprite in sprites:
            if self.score_hides_sprite(sprite):
                continue
            member = sprite["member"] if "member" in sprite else sprite["m"]
            # Ground is already in the expanded backdrop.
            if not member or self.mname(member) in ("", "nothing", "ground"):
                continue
            width = sprite.get("w") or 0
            height = sprite.get("h") or 0
            if width <= 0 or height <= 0:
                continue
            ink = sprite.get("ink", 8)
            drawn = self.surface(member, width, height, ink != 0)
            if not drawn:
                continue
            image, reg = drawn
            x, y = to_screen(sprite.get("x", 0), sprite.get("y", 0))
            self.screen.blit(image, (x - reg[0], y - reg[1]))
        if self.mode == "card":
            self.draw_prompt("Click to play again")

    def draw_menu(self):
        title_font = pygame.font.SysFont("sans", 64, bold=True)
        body = pygame.font.SysFont("sans", 26)
        small = pygame.font.SysFont("sans", 20)
        cx, cy = STAGE_W // 2, STAGE_H // 2
        title = title_font.render("Snowcraft", True, INK)
        self.screen.blit(title, title.get_rect(center=(cx, cy - 220)))

        def paint_btn(rect, label, selected, fill):
            pygame.draw.rect(self.screen, fill, rect, border_radius=8)
            border = INK if selected else (160, 180, 200)
            width = 4 if selected else 2
            pygame.draw.rect(self.screen, border, rect, width=width, border_radius=8)
            text = body.render(label, True, INK)
            self.screen.blit(text, text.get_rect(center=rect.center))

        def paint_tip(text, center):
            label = small.render(text, True, MENU_ACCENT)
            rect = label.get_rect(center=center)
            pad = rect.inflate(16, 8)
            pygame.draw.rect(self.screen, WHITE, pad, border_radius=6)
            self.screen.blit(label, rect)

        self.menu_rects = {}
        if self.menu_page == "main":
            paint_tip("Pick a side for classic Start", (cx, cy - 155))
            btn_w, btn_h = 320, 58
            gap = 36
            red_rect = pygame.Rect(0, 0, btn_w, btn_h)
            red_rect.center = (cx - btn_w // 2 - gap // 2, cy - 80)
            green_rect = pygame.Rect(0, 0, btn_w, btn_h)
            green_rect.center = (cx + btn_w // 2 + gap // 2, cy - 80)
            start_rect = pygame.Rect(0, 0, 200, 48)
            start_rect.center = (cx, cy - 5)
            demo_rect = pygame.Rect(0, 0, 240, 46)
            demo_rect.center = (cx - 260, cy + 70)
            pvp_rect = pygame.Rect(0, 0, 240, 46)
            pvp_rect.center = (cx, cy + 70)
            adv_rect = pygame.Rect(0, 0, 240, 46)
            adv_rect.center = (cx + 260, cy + 70)
            self.menu_rects = {
                "team_red": red_rect,
                "team_green": green_rect,
                "start": start_rect,
                "battle_demo": demo_rect,
                "pvp_battle": pvp_rect,
                "adventure": adv_rect,
            }
            paint_btn(red_rect, "Play as Red (default)", self.player_team == "red", (235, 210, 210))
            paint_btn(green_rect, "Play as Green", self.player_team == "green", (210, 235, 210))
            paint_btn(start_rect, "Start", False, WHITE)
            paint_btn(demo_rect, "Battle", False, (230, 236, 242))
            paint_btn(pvp_rect, "1vs1", False, (236, 230, 242))
            paint_btn(adv_rect, "Adventure", False, (242, 230, 210))
            hint = "Battle · 1vs1 · Adventure"
            if self.cheat_last:
                hint += "  ·  -c: last level"
            paint_tip(hint, (cx, cy + 145))
        elif self.menu_page == "demo":
            paint_tip("Battle — AI armies (click a kid to claim them)", (cx, cy - 120))
            a = pygame.Rect(0, 0, 280, 52)
            a.center = (cx, cy - 40)
            b = pygame.Rect(0, 0, 280, 52)
            b.center = (cx, cy + 30)
            c = pygame.Rect(0, 0, 280, 52)
            c.center = (cx, cy + 100)
            back = pygame.Rect(0, 0, 180, 44)
            back.center = (cx, cy + 175)
            self.menu_rects = {
                "demo_spectate": a,
                "demo_join_red": b,
                "demo_join_green": c,
                "back": back,
            }
            paint_btn(a, "Spectate (AI vs AI)", False, WHITE)
            paint_btn(b, "Join as Red (mouse)", False, (235, 210, 210))
            paint_btn(c, "Join as Green (click + arrows)", False, (210, 235, 210))
            paint_btn(back, "Back", False, (230, 236, 242))
        elif self.menu_page == "adventure":
            paint_tip("Adventure — trek to the upper-left", (cx, cy - 100))
            a = pygame.Rect(0, 0, 320, 56)
            a.center = (cx, cy - 20)
            b = pygame.Rect(0, 0, 320, 56)
            b.center = (cx, cy + 55)
            back = pygame.Rect(0, 0, 180, 44)
            back.center = (cx, cy + 140)
            self.menu_rects = {"adv_1p": a, "adv_2p": b, "back": back}
            paint_btn(a, "1 Player", False, WHITE)
            paint_btn(b, "2 Players (coop)", False, (242, 230, 210))
            paint_btn(back, "Back", False, (230, 236, 242))
            paint_tip(
                "Coop: keys aim · mouse click-drags kid (throw fixed UL)",
                (cx, cy + 200),
            )

    def draw_prompt(self, text):
        font = pygame.font.SysFont("sans", 18)
        label = font.render(text, True, (20, 60, 90))
        cx, cy = to_screen(PLAY_W // 2, PLAY_H - 22)
        rect = label.get_rect(center=(cx, cy))
        pad = rect.inflate(16, 8)
        pygame.draw.rect(self.screen, WHITE, pad)
        self.screen.blit(label, rect)

    # --- PvP Battle + demo join controls --------------------------------

    def handle_pvp_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.on_mouse_move(to_play(event.pos))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.on_mouse_down(to_play(event.pos))
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.on_mouse_up(to_play(event.pos))
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_PAGEDOWN:
                self.cycle_pvp_green(1)
            elif event.key == pygame.K_PAGEUP:
                self.cycle_pvp_green(-1)
            elif event.key == pygame.K_SPACE:
                green = self.pvp_green_active
                if not green or self.mname(green["member"]) == "nothing":
                    return
                if self.logic_name(green["member"]).startswith("G Hit"):
                    return
                self.pvp_green_charge = True
                self.pvp_green_charge_start = self.ticks
                green["power"] = 0
                self.set_member(green, "G cock")
        elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
            if not self.pvp_green_charge:
                return
            self.pvp_green_charge = False
            self.pvp_green_throw()

    def cycle_pvp_green(self, step):
        living = [g for g in self.greens if self.mname(g["member"]) != "nothing"]
        if not living:
            self.pvp_green_active = None
            self.clear_battle_select_ring()
            return
        if self.pvp_green_active not in living:
            self.pvp_green_active = living[0]
        else:
            idx = living.index(self.pvp_green_active)
            self.pvp_green_active = living[(idx + step) % len(living)]
        self.pvp_green_charge = False
        self.refresh_battle_select_ring(self.pvp_green_active)

    def update_pvp_green(self):
        green = self.pvp_green_active
        if not green or self.mname(green["member"]) == "nothing":
            self.cycle_pvp_green(1)
            green = self.pvp_green_active
            if not green:
                self.clear_battle_select_ring()
                return
        name = self.logic_name(green["member"])
        stunned = name.startswith("G Hit") or name in ("G ow", "G down", "G recover")
        keys = pygame.key.get_pressed()
        dx = dy = 0.0
        if not stunned:
            if keys[pygame.K_LEFT]:
                dx -= 1
            if keys[pygame.K_RIGHT]:
                dx += 1
            if keys[pygame.K_UP]:
                dy -= 1
            if keys[pygame.K_DOWN]:
                dy += 1
        if dx or dy:
            length = (dx * dx + dy * dy) ** 0.5
            dx, dy = dx / length, dy / length
            green["x"] = max(40, min(int(PLAY_W * 0.48), green["x"] + dx * ADV_SPEED))
            green["y"] = max(16, min(PLAY_H - 16, green["y"] + dy * ADV_SPEED))
            self.sync_shadow(green)
            # Keep cock pose while charging; only animate walk when not loading.
            if not self.pvp_green_charge and name in (
                "G ready", "G Walk H1", "G Walk H2", "G Walk V1", "G Walk V2"
            ):
                step = "G Walk V2" if name == "G Walk V1" else "G Walk V1"
                if self.ticks % 8 == 0:
                    self.set_member(green, step)
        elif not self.pvp_green_charge and name.startswith("G Walk"):
            self.set_member(green, "G ready")
        if self.pvp_green_charge and not stunned:
            held = max(0, (self.ticks - self.pvp_green_charge_start) // 5)
            green["power"] = min(8, held)
            self.set_member(green, "G cock")
        self.refresh_battle_select_ring(green)

    def pvp_green_throw(self):
        green = self.pvp_green_active
        if not green or self.mname(green["member"]) == "nothing":
            return
        slot = self.free_ball(40, 49)
        if slot is None:
            self.set_member(green, "G ready")
            self.refresh_battle_select_ring(green)
            return
        power = green.get("power", 0)
        self.set_member(green, "G toss")
        green["move"] = 4
        # Classic green direction: bottom-right.
        self.launch(slot, green["x"], green["y"], power, 20, 10)
        self.refresh_battle_select_ring(green)

    def handle_demo_green_event(self, event):
        green = self.demo_hero
        if not green:
            return
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if self.mname(green["member"]) == "nothing":
                return
            if self.logic_name(green["member"]).startswith("G Hit"):
                return
            self.pvp_green_charge = True
            self.pvp_green_charge_start = self.ticks
            green["power"] = 0
            self.set_member(green, "G cock")
        elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
            if not self.pvp_green_charge:
                return
            self.pvp_green_charge = False
            self.demo_green_throw()

    def update_demo_green(self):
        green = self.demo_hero
        if not green or self.mname(green["member"]) == "nothing":
            self.clear_battle_select_ring()
            return
        name = self.logic_name(green["member"])
        stunned = name.startswith("G Hit") or name in ("G ow", "G down", "G recover")
        keys = pygame.key.get_pressed()
        dx = dy = 0.0
        if not stunned:
            if keys[pygame.K_LEFT]:
                dx -= 1
            if keys[pygame.K_RIGHT]:
                dx += 1
            if keys[pygame.K_UP]:
                dy -= 1
            if keys[pygame.K_DOWN]:
                dy += 1
        if dx or dy:
            length = (dx * dx + dy * dy) ** 0.5
            dx, dy = dx / length, dy / length
            green["x"] = max(20, min(PLAY_W - 20, green["x"] + dx * ADV_SPEED))
            green["y"] = max(20, min(PLAY_H - 20, green["y"] + dy * ADV_SPEED))
            self.sync_shadow(green)
        if self.pvp_green_charge and not stunned:
            held = max(0, (self.ticks - self.pvp_green_charge_start) // 5)
            green["power"] = min(8, held)
            self.set_member(green, "G cock")
        self.refresh_battle_select_ring(green)

    def demo_green_throw(self):
        green = self.demo_hero
        if not green or self.mname(green["member"]) == "nothing":
            return
        slot = self.free_ball(40, 49)
        if slot is None:
            self.set_member(green, "G ready")
            return
        power = green.get("power", 0)
        self.set_member(green, "G toss")
        green["move"] = 4
        foe = self.nearest_foe(green)
        if foe:
            dx = foe["x"] - green["x"]
            dy = foe["y"] - green["y"]
            length = max(1.0, (dx * dx + dy * dy) ** 0.5)
            vx = int(dx / length * (14 + power))
            vy = int(dy / length * (10 + power * 0.6))
            self.launch(slot, green["x"], green["y"], power, vx, vy)
        else:
            self.launch(slot, green["x"], green["y"], power, 20, 10)

    # --- Adventure mode -------------------------------------------------

    def start_adventure(self, coop=False):
        self.battle_demo = False
        self.pvp_battle = False
        self.player_team = "red"
        self.adv_coop = coop
        self.flourish = None
        self.drag = None
        self.hover = None
        self.charge_held = False
        self.charge_held_mouse = False
        self.lives = ADV_LIVES
        self.lives_kb = ADV_LIVES
        self.lives_mouse = ADV_LIVES
        self.adv_kills = 0
        self.adv_won = False
        self.invuln_until = 0
        self.invuln_until_mouse = 0
        self.facing = (-1.0, -0.5)
        self.facing_mouse = (-1.0, -0.5)
        self.mode = "adventure"
        tag = "coop" if coop else "solo"
        pygame.display.set_caption(f"Snowcraft {VERSION} — adventure ({tag})")
        self.actors = {}
        self.next_channel = 200
        self.demo_hero = None
        self.pvp_green_active = None
        for channel in list(range(33, 36)) + list(range(40, 60)):
            self.actors[channel] = self.empty_actor(channel)
        self.greens = []
        self.reds = []
        self.balls = []
        self.dead_greens = 0
        self.dead_reds = 0
        # Keyboard hero (aims). Optional mouse hero (fixed upper-left throws).
        hx, hy = ADV_WORLD_W - 160, ADV_WORLD_H - 140
        self.hero = self.spawn_adventure_unit("red", hx, hy, hero=True)
        self.hero["control"] = "kb"
        self.reds = [self.hero]
        self.hero_mouse = None
        if coop:
            self.hero_mouse = self.spawn_adventure_unit(
                "red", hx + 50, hy + 30, hero=True
            )
            self.hero_mouse["control"] = "mouse"
            self.reds.append(self.hero_mouse)
        vw, vh = ADV_VIEW_W / ADV_ZOOM, ADV_VIEW_H / ADV_ZOOM
        self.cam_x = self.hero["x"] - vw / 2
        self.cam_y = self.hero["y"] - vh / 2
        self.build_encounters()
        for channel in range(40, 60):
            actor = self.actors[channel]
            actor.update(
                kind="ball", team="green" if channel < 50 else "red",
                clock=self.ticks, range=0, vx=0, vy=0,
            )
            self.balls.append(actor)

    def build_encounters(self):
        """Ten stops from SE toward NW; last is the yellow boss."""
        self.encounters = []
        self.adv_goal = 0
        start = (ADV_WORLD_W - 280, ADV_WORLD_H - 220)
        end = (180, 160)
        for i, count in enumerate(ADV_WAVES):
            t = (i + 1) / ADV_ENCOUNTERS
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t
            boss = i == ADV_ENCOUNTERS - 1
            self.encounters.append({
                "x": x, "y": y, "count": count, "boss": boss,
                "spawned": False, "units": [],
            })
            self.adv_goal += count

    def spawn_adventure_unit(self, team, x, y, hero=False, boss=False):
        sh = self.alloc_channel()
        ch = self.alloc_channel()
        fighter = self.empty_actor(ch)
        shadow = self.empty_actor(sh)
        if team == "red":
            self.set_member(fighter, "R ready")
            fighter.update(
                kind="red", team="red", ai=not hero, hero=hero,
                x=x, y=y, move=0, tempo=5, clock=self.ticks, hits=0,
                direction=(-2, -1), steps=0, power=0,
            )
        else:
            pose_team = "yellow" if boss else "green"
            fighter["team"] = pose_team
            ready = "Y ready" if boss else "G ready"
            self.set_member(fighter, ready)
            fighter.update(
                kind="green", team=pose_team, ai=True, boss=boss,
                hit_limit=ADV_BOSS_HITS if boss else 3,
                x=x, y=y, move=random.randint(1, 8), tempo=5,
                clock=self.ticks, hits=0, direction=(2, 1), steps=0, power=0,
            )
            self.greens.append(fighter)
        self.set_member(shadow, "shadow")
        shadow["x"] = x
        shadow["y"] = y
        fighter["shadow"] = shadow
        self.actors[ch] = fighter
        self.actors[sh] = shadow
        return fighter

    def handle_adventure_event(self, event):
        # Keyboard hero: Space charge (can aim via movement).
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            hero = self.hero
            if not hero or self.mname(hero["member"]) == "nothing":
                return
            name = self.mname(hero["member"])
            if name.startswith("R hit") or name.startswith("R daze"):
                return
            if hero.get("adventure_getup"):
                return
            self.charge_held = True
            self.charge_start = self.ticks
            hero["power"] = 0
            self.set_member(hero, "R cock")
            self.show_aim(hero, "R cock", "power 0")
        elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
            if not self.charge_held:
                return
            self.charge_held = False
            self.adventure_throw(self.hero, aim=True)
        # Mouse hero (coop): classic click-drag on the kid; release throws (fixed UL).
        if self.adv_coop and self.hero_mouse:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                hero = self.hero_mouse
                if not hero or self.mname(hero["member"]) == "nothing":
                    return
                name = self.mname(hero["member"])
                if name.startswith("R hit") or name.startswith("R daze"):
                    return
                if hero.get("adventure_getup"):
                    return
                if not self.adventure_mouse_hero_hit(event.pos):
                    return
                wx, wy = self.screen_to_world(event.pos)
                hero["off"] = (wx - hero["x"], wy - hero["y"])
                self.charge_held_mouse = True
                self.charge_start_mouse = self.ticks
                hero["power"] = 0
                self.set_member(hero, "R cock")
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if not self.charge_held_mouse:
                    return
                self.charge_held_mouse = False
                self.adventure_throw(self.hero_mouse, aim=False)

    def adventure_throw(self, hero, aim=True):
        if not hero or self.mname(hero["member"]) == "nothing":
            self.hide_aim()
            return
        if hero["member"] >= self.m_rhit and not self.mname(hero["member"]).startswith("R cock"):
            self.hide_aim()
            return
        slot = self.free_ball(50, 59)
        if slot is None:
            self.set_member(hero, "R ready")
            self.hide_aim()
            return
        power = hero.get("power", 0)
        if aim:
            fx, fy = self.facing
            length = max(0.15, (fx * fx + fy * fy) ** 0.5)
            fx, fy = fx / length, fy / length
            speed = 10 + power
            vx = int(round(fx * speed * 1.4))
            vy = int(round(fy * speed))
            if vx == 0 and vy == 0:
                vx, vy = -14, -7
        else:
            # Fixed classic red direction: top-left.
            vx, vy = -20, -10
        self.set_member(hero, "R toss")
        hero["move"] = 4
        self.launch(slot, hero["x"], hero["y"], power, vx, vy)
        self.hide_aim()

    def resolve_hero_hit(self, red):
        red["hits"] = red.get("hits", 0) + 1
        if red["hits"] < 2:
            self.sound("bird_tweets")
            self.set_member(red, "R daze1")
            red["steps"] = 25
            red["move"] = 3
            return
        self.sound("Ahhhh!")
        red["hits"] = 0
        is_mouse = red is self.hero_mouse
        if is_mouse:
            self.lives_mouse -= 1
            self.charge_held_mouse = False
            self.invuln_until_mouse = self.ticks + TICK_HZ
            lives_left = self.lives_mouse
        else:
            self.lives -= 1
            self.lives_kb = self.lives
            self.charge_held = False
            self.hide_aim()
            self.invuln_until = self.ticks + TICK_HZ
            lives_left = self.lives
        if lives_left <= 0:
            shadow = self.shadow_of(red)
            if shadow:
                shadow["x"] = red["x"]
                shadow["y"] = red["y"]
                self.set_member(shadow, "R dead")
            self.set_member(red, "nothing")
            living = [
                u for u in self.reds
                if u.get("hero") and self.mname(u["member"]) != "nothing"
            ]
            if not living:
                self.begin_adventure_end(False)
            return
        red["adventure_getup"] = True
        red["move"] = 8
        self.set_member(red, "R hit2")

    def adventure_heroes_alive(self):
        return [
            u for u in self.reds
            if u.get("hero") and self.mname(u["member"]) != "nothing"
        ]

    def tick_green_adventure(self, green, name):
        if name == "G ready":
            heroes = self.adventure_heroes_alive()
            if not heroes:
                return
            target = min(
                heroes,
                key=lambda h: (h["x"] - green["x"]) ** 2 + (h["y"] - green["y"]) ** 2,
            )
            roll = random.randint(1, 10)
            if roll <= 4:
                green["move"] = random.randint(8, 20)
                self.set_member(green, self.team_pose(green, "G Walk V1"))
                dx = target["x"] - green["x"]
                dy = target["y"] - green["y"]
                green["direction"] = (
                    2 if dx >= 0 else -2,
                    1 if dy >= 0 else -1,
                )
            elif roll <= 7:
                green["move"] = 5
                self.set_member(green, self.team_pose(green, "G windup"))
        elif name == "G windup":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G cock"))
                green["move"] = random.randint(1, 8) + 4
        elif name == "G cock":
            if green["move"] == 0:
                self.green_throw(green)
        elif name == "G toss":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G ready"))
        elif name == "G Walk H1":
            self.step_green(green, "G Walk H2", "G ready")
        elif name == "G Walk H2":
            self.step_green(green, "G Walk H1", "G ready")
        elif name == "G Walk V1":
            self.step_green(green, "G Walk V2", "G ready")
        elif name == "G Walk V2":
            self.step_green(green, "G Walk V1", "G ready")
        elif name == "G Hit":
            green["move"] = 1
            self.set_member(green, self.team_pose(green, "G Hit2"))
        elif name == "G Hit2":
            if green["move"] == 0:
                self.resolve_green_hit(green)
        elif name == "G down":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G ow"))
                shadow = self.shadow_of(green)
                if shadow:
                    self.set_member(shadow, "shadow")
                    shadow["x"] = green["x"]
                    shadow["y"] = green["y"]
                green["move"] = 5
        elif name == "G ow":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G recover"))
                green["move"] = 5
        elif name == "G recover":
            if green["move"] == 0:
                self.set_member(green, self.team_pose(green, "G ready"))

    def tick_adventure(self):
        if self.flourish:
            kind, until = self.flourish
            if self.ticks >= until and not self.sound_busy():
                self.flourish = None
                self.enter_menu()
            return
        self.update_adventure_player()
        self.update_encounters()
        for green in list(self.greens):
            self.tick_green(green)
        for red in list(self.reds):
            self.tick_red(red)
        for ball in self.balls:
            self.tick_ball(ball)
        heroes = self.adventure_heroes_alive()
        if heroes:
            cx = sum(h["x"] for h in heroes) / len(heroes)
            cy = sum(h["y"] for h in heroes) / len(heroes)
            vw, vh = ADV_VIEW_W / ADV_ZOOM, ADV_VIEW_H / ADV_ZOOM
            self.cam_x = max(0, min(ADV_WORLD_W - vw, cx - vw / 2))
            self.cam_y = max(0, min(ADV_WORLD_H - vh, cy - vh / 2))
        if self.adv_kills >= self.adv_goal and self.adv_goal > 0:
            self.begin_adventure_end(True)

    def update_adventure_player(self):
        self._update_kb_hero()
        if self.adv_coop:
            self._update_mouse_hero()

    def _update_kb_hero(self):
        hero = self.hero
        if not hero or self.mname(hero["member"]) == "nothing":
            return
        name = self.mname(hero["member"])
        stunned = (
            name.startswith("R hit")
            or name.startswith("R daze")
            or hero.get("adventure_getup")
        )
        keys = pygame.key.get_pressed()
        dx = dy = 0.0
        if not stunned:
            if keys[pygame.K_LEFT]:
                dx -= 1
            if keys[pygame.K_RIGHT]:
                dx += 1
            if keys[pygame.K_UP]:
                dy -= 1
            if keys[pygame.K_DOWN]:
                dy += 1
        if dx or dy:
            length = (dx * dx + dy * dy) ** 0.5
            dx, dy = dx / length, dy / length
            self.facing = (dx, dy)
            hero["x"] = max(40, min(ADV_WORLD_W - 40, hero["x"] + dx * ADV_SPEED))
            hero["y"] = max(40, min(ADV_WORLD_H - 40, hero["y"] + dy * ADV_SPEED))
            self.sync_shadow(hero)
            if not self.charge_held and name in ("R ready", "R Auto walk_1", "R Auto walk_2", "R pop"):
                step = "R Auto walk_2" if name == "R Auto walk_1" else "R Auto walk_1"
                if self.ticks % 8 == 0:
                    self.set_member(hero, step)
                    if not self.sound_busy():
                        self.sound("step")
        elif not self.charge_held and name.startswith("R Auto walk"):
            self.set_member(hero, "R ready")
        if self.charge_held and hero and not stunned:
            held = max(0, (self.ticks - self.charge_start) // 5)
            hero["power"] = min(8, held)
            self.set_member(hero, "R cock")
            self.show_aim(hero, "R cock", f"power {hero['power']}")
            self.sync_shadow(hero)

    def screen_to_world(self, pos):
        mx, my = pos
        wx = (mx - ADV_ORIGIN_X) / ADV_ZOOM + self.cam_x
        wy = (my - ADV_ORIGIN_Y) / ADV_ZOOM + self.cam_y
        return wx, wy

    def adventure_mouse_hero_hit(self, screen_pos):
        """True if the screen click lands on the coop mouse hero sprite."""
        hero = self.hero_mouse
        if not hero or self.mname(hero["member"]) == "nothing":
            return False
        drawn = self.adventure_surface(
            hero["member"], hero.get("w") or 0, hero.get("h") or 0, False
        )
        if not drawn:
            return False
        image, reg = drawn
        sx, sy = self.world_to_screen(hero["x"], hero["y"])
        rect = pygame.Rect(sx - reg[0], sy - reg[1], image.get_width(), image.get_height())
        return rect.collidepoint(screen_pos)

    def _update_mouse_hero(self):
        """Classic drag: only moves while the button is held on this kid."""
        hero = self.hero_mouse
        if not hero or self.mname(hero["member"]) == "nothing":
            return
        name = self.mname(hero["member"])
        stunned = (
            name.startswith("R hit")
            or name.startswith("R daze")
            or hero.get("adventure_getup")
        )
        if stunned:
            if self.charge_held_mouse:
                self.charge_held_mouse = False
                self.hide_aim()
            return
        if not self.charge_held_mouse:
            return
        wx, wy = self.screen_to_world(pygame.mouse.get_pos())
        off = hero.get("off", (0, 0))
        hero["x"] = max(40, min(ADV_WORLD_W - 40, wx - off[0]))
        hero["y"] = max(40, min(ADV_WORLD_H - 40, wy - off[1]))
        held = max(0, (self.ticks - self.charge_start_mouse) // 5)
        hero["power"] = min(8, held)
        self.set_member(hero, "R cock")
        self.show_aim(hero, "R cock", f"power {hero['power']}")
        self.sync_shadow(hero)

    def update_encounters(self):
        heroes = self.adventure_heroes_alive()
        if not heroes:
            return
        for enc in self.encounters:
            if enc["spawned"]:
                enc["units"] = [
                    u for u in enc["units"] if self.mname(u["member"]) != "nothing"
                ]
                continue
            near = False
            for h in heroes:
                dx = h["x"] - enc["x"]
                dy = h["y"] - enc["y"]
                if dx * dx + dy * dy <= 220 * 220:
                    near = True
                    break
            if not near:
                continue
            enc["spawned"] = True
            for n in range(enc["count"]):
                ox = enc["x"] + random.randint(-50, 50) + (n % 3) * 28
                oy = enc["y"] + random.randint(-40, 40) + (n // 3) * 32
                unit = self.spawn_adventure_unit(
                    "green", ox, oy, boss=enc["boss"] and n == 0,
                )
                enc["units"].append(unit)

    def begin_adventure_end(self, won):
        if self.flourish:
            return
        self.adv_won = won
        if won:
            self.sound("ugly")
            for h in self.adventure_heroes_alive():
                self.set_member(h, "R rest")
        else:
            self.sound("laugh")
            yea = self.mid("G yea")
            for green in self.greens:
                if self.mname(green["member"]) != "nothing":
                    self.set_member_num(green, yea + random.randint(0, 2))
        self.flourish = ("adventure", self.ticks + TICK_HZ * 2)
        self.charge_held = False
        self.charge_held_mouse = False
        self.hide_aim()

    def world_to_screen(self, x, y):
        return (
            int((x - self.cam_x) * ADV_ZOOM) + ADV_ORIGIN_X,
            int((y - self.cam_y) * ADV_ZOOM) + ADV_ORIGIN_Y,
        )

    def adventure_surface(self, member, width, height, matte):
        """Like surface(), but cached at adventure zoom."""
        key = ("adv", member, width, height, matte, ADV_ZOOM)
        cached = self.images.get(key)
        if cached:
            return cached
        drawn = self.surface(member, width, height, matte)
        if not drawn:
            return None
        image, reg = drawn
        zw = max(1, int(round(image.get_width() * ADV_ZOOM)))
        zh = max(1, int(round(image.get_height() * ADV_ZOOM)))
        zoomed = pygame.transform.scale(image, (zw, zh))
        if matte:
            zoomed.set_colorkey(WHITE)
        zreg = (reg[0] * ADV_ZOOM, reg[1] * ADV_ZOOM)
        self.images[key] = (zoomed, zreg)
        return self.images[key]

    def draw_adventure(self):
        # Fill the whole window with scrolling snow (no fight-card letterbox).
        tile = self.adv_tile_zoomed
        tw, th = tile.get_size()
        ox = -int(self.cam_x * ADV_ZOOM) % tw
        oy = -int(self.cam_y * ADV_ZOOM) % th
        y = oy - th
        while y < STAGE_H + th:
            x = ox - tw
            while x < STAGE_W + tw:
                self.screen.blit(tile, (x, y))
                x += tw
            y += th
        view = pygame.Rect(ADV_ORIGIN_X, ADV_ORIGIN_Y, ADV_VIEW_W, ADV_VIEW_H)
        self.screen.set_clip(view)
        sprites = sorted(self.actors.values(), key=lambda actor: actor["ch"])
        for sprite in sprites:
            member = sprite["member"]
            if not member or self.mname(member) in ("", "nothing", "ground"):
                continue
            width = sprite.get("w") or 0
            height = sprite.get("h") or 0
            if width <= 0 or height <= 0:
                continue
            drawn = self.adventure_surface(
                member, width, height, sprite.get("ink", 8) != 0
            )
            if not drawn:
                continue
            image, reg = drawn
            sx, sy = self.world_to_screen(sprite.get("x", 0), sprite.get("y", 0))
            self.screen.blit(image, (sx - reg[0], sy - reg[1]))
        self.screen.set_clip(None)
        # Lives HUD inside the adventure view — light pad so red text stays readable.
        font = pygame.font.SysFont("sans", 28, bold=True)
        if self.adv_coop:
            label = font.render(
                f"P1 (keys): {self.lives}   P2 (mouse): {self.lives_mouse}",
                True,
                LIVES_RED,
            )
        else:
            label = font.render(f"Lives: {self.lives}", True, LIVES_RED)
        hud_pos = (ADV_ORIGIN_X + 20, ADV_ORIGIN_Y + ADV_VIEW_H - 48)
        pad = label.get_rect(topleft=hud_pos).inflate(18, 10)
        pygame.draw.rect(self.screen, WHITE, pad, border_radius=6)
        pygame.draw.rect(self.screen, (200, 210, 220), pad, width=1, border_radius=6)
        self.screen.blit(label, label.get_rect(center=pad.center))
        if self.flourish and self.flourish[0] == "adventure":
            font2 = pygame.font.SysFont("sans", 22)
            text = "Clear!" if self.adv_won else "Out of lives"
            msg = font2.render(text, True, INK)
            rect = msg.get_rect(
                center=(STAGE_W // 2, ADV_ORIGIN_Y + ADV_VIEW_H - 48)
            )
            end_pad = rect.inflate(20, 10)
            pygame.draw.rect(self.screen, WHITE, end_pad, border_radius=6)
            self.screen.blit(msg, rect)


def main():
    Game().run()


if __name__ == "__main__":
    main()
