"""Game UI - Cyberpunk Neon Edition."""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pygame

from .agent import QLearningAgent, QLearningConfig
from .audio import AudioManager
from .config import LunarTrackConfig
from .env import LunarTrackEnv
from .levels import LevelManager
from .logger import GameLogger
from .particles import ParticleSystem

# -- Cyberpunk color system --------------------------------------------------
CYBER_BG      = (5, 5, 20)
CYBER_BLUE    = (0, 207, 255)
CYBER_PURPLE  = (155, 89, 255)
CYBER_PINK    = (255, 45, 120)
CYBER_GREEN   = (0, 255, 130)
CYBER_YELLOW  = (255, 220, 0)
CYBER_PANEL   = (8, 8, 38)
CYBER_TEXT    = (200, 235, 255)
CYBER_DIM     = (70, 95, 130)
CYBER_BORDER  = (0, 90, 160)


def _lerp(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * max(0.0, min(1.0, t)))


def _lerp_color(c1, c2, t: float):
    return (_lerp(c1[0], c2[0], t), _lerp(c1[1], c2[1], t), _lerp(c1[2], c2[2], t))


# -- Data stream particles (background FX) -----------------------------------
class _DataDot:
    __slots__ = ('x', 'y', 'speed', 'alpha', 'size')

    def __init__(self, width: int, height: int):
        self.x = random.randint(0, width)
        self.y = random.uniform(-height, 0)
        self.speed = random.uniform(40, 130)
        self.alpha = random.randint(30, 110)
        self.size = random.randint(1, 3)

    def update(self, dt: float, height: int, width: int) -> None:
        self.y += self.speed * dt
        if self.y > height + 4:
            self.y = random.uniform(-60, 0)
            self.x = random.randint(0, width)
            self.speed = random.uniform(40, 130)


class GameUI:
    """Game interface - Cyberpunk Neon Edition."""

    def __init__(self, width: int = 1024, height: int = 768):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Lunar Rover Pushbox - Q-Learning AI")

        self.clock = pygame.time.Clock()
        # Typography tuned for cleaner, less heavy UI text rendering.
        self.font = self._load_font(17)
        self.big_font = self._load_font(24)
        self.title_font = self._load_font(40)
        self.huge_font = self._load_font(50)

        # Game components
        self.env: LunarTrackEnv | None = None
        self.agent: QLearningAgent | None = None
        self.level_manager = LevelManager()
        self.logger = GameLogger()
        self.audio = AudioManager(enabled=True)
        self.particles = ParticleSystem()

        # Runtime state
        self.mode = "menu"
        self.ai_mode = False
        self.episode_count = 0
        self.success_count = 0
        self.total_reward = 0.0
        self.best_time = float('inf')
        self.game_result: dict = {}

        # Training data
        self.training_history = {
            'episodes': [], 'rewards': [], 'successes': [], 'epsilon': []
        }

        # Data stream background particles
        self._data_dots = [_DataDot(width, height) for _ in range(55)]

        # Pre-generated scanline overlay
        self._scanline_surf = self._make_scanlines()

        self.logger.info("Game initialized (cyberpunk mode)")

    # -- Utility methods ------------------------------------------------------

    def _load_font(self, size: int):
        fonts = [
            # Prefer regular Latin UI fonts to avoid heavy glyph weight.
            'avenirnext', 'helveticaneue', 'segoeui', 'arial', 'dejavusans', 'notosans',
            # CJK fallback if the system lacks Latin candidates.
            'microsoftyahei', 'simhei', 'arialuni', 'wenquanyimicrohei', 'simsun',
        ]
        for name in fonts:
            path = pygame.font.match_font(name)
            if path:
                return pygame.font.Font(path, size)
        return pygame.font.SysFont('arial', size)

    def _make_scanlines(self) -> pygame.Surface:
        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        for y in range(0, self.height, 3):
            pygame.draw.line(surf, (0, 0, 0, 18), (0, y), (self.width, y))
        return surf

    # -- Drawing helpers ------------------------------------------------------

    def _draw_neon_rect(self, surface: pygame.Surface, rect: pygame.Rect,
                        color, radius: int = 10, layers: int = 4) -> None:
        """Draw a neon glowing rectangular border."""
        for i in range(layers, 0, -1):
            alpha = int(55 * i / layers)
            exp = rect.inflate(i * 4, i * 4)
            s = pygame.Surface((exp.width, exp.height), pygame.SRCALPHA)
            pygame.draw.rect(s, (*color, alpha), s.get_rect(), 2, border_radius=radius + i)
            surface.blit(s, exp.topleft)
        pygame.draw.rect(surface, color, rect, 2, border_radius=radius)

    def _draw_neon_text(self, surface: pygame.Surface, text: str,
                        font, color, pos, glow_r: int = 3, center: bool = False) -> None:
        """Draw neon text with outer glow."""
        rendered = font.render(text, True, color)
        gx, gy = pos
        if center:
            gx -= rendered.get_width() // 2
            gy -= rendered.get_height() // 2
        if glow_r > 0:
            glow = font.render(text, True, color)
            glow.set_alpha(45)
            offsets = [(-glow_r, 0), (glow_r, 0), (0, -glow_r), (0, glow_r)]
            for ox, oy in offsets:
                surface.blit(glow, (gx + ox, gy + oy))
        surface.blit(rendered, (gx, gy))

    def _draw_neon_button(self, surface: pygame.Surface, rect: pygame.Rect,
                          text: str, font, hover: bool = False,
                          color=None, scan_t: int = 0) -> None:
        """Draw a neon glowing button."""
        btn_color = color or (CYBER_PURPLE if hover else CYBER_BLUE)
        bg_alpha = 200 if hover else 160

        # Background
        bg = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        r_inner = (*CYBER_PANEL, bg_alpha)
        pygame.draw.rect(bg, r_inner, bg.get_rect(), border_radius=10)
        surface.blit(bg, rect.topleft)

        # Neon border
        self._draw_neon_rect(surface, rect, btn_color, radius=10, layers=4 if hover else 2)

        # Hover scanline effect
        if hover:
            scan_x = (scan_t // 3) % rect.width
            scan_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            pygame.draw.line(scan_surf, (*btn_color, 80), (scan_x, 0), (scan_x, rect.height), 2)
            # Left-side gradient flare
            for gw in range(8, 0, -1):
                a = int(25 * gw / 8)
                pygame.draw.line(scan_surf, (*btn_color, a),
                                 (scan_x - gw, 0), (scan_x - gw, rect.height), 1)
            surface.blit(scan_surf, rect.topleft)

        # Text
        self._draw_neon_text(surface, text, font, CYBER_TEXT,
                             rect.center, glow_r=1, center=True)

    def _draw_cyber_background(self, t_ms: int = 0) -> None:
        """Draw the cyberpunk background: dark base + perspective grid + data stream + stars + scanlines."""
        self.screen.fill(CYBER_BG)

        # Perspective grid converging to a vanishing point
        vp_x, vp_y = self.width // 2, self.height + 200
        grid_color = (0, 40, 80)
        for i in range(-12, 13):
            sx = self.width // 2 + i * 90
            pygame.draw.line(self.screen, grid_color, (sx, 0), (vp_x, vp_y), 1)
        for row in range(8):
            fy = self.height * (0.15 + row * 0.12)
            y = int(fy)
            t_row = row / 8
            alpha_w = int(20 + t_row * 35)
            surf = pygame.Surface((self.width, 1), pygame.SRCALPHA)
            surf.fill((0, 50, 90, alpha_w))
            self.screen.blit(surf, (0, y))

        # Sparse dim stars
        np.random.seed(42)
        for i in range(80):
            sx = int((i * 997) % self.width)
            sy = int((i * 571) % self.height)
            brightness = int(40 + 50 * np.sin(i + t_ms / 1800))
            brightness = max(0, min(255, brightness))
            sz = 1 if i % 4 else 2
            star_b = max(0, min(255, brightness + 15))
            pygame.draw.circle(self.screen, (brightness, brightness, star_b), (sx, sy), sz)

        # Data stream particles
        for dot in self._data_dots:
            if dot.alpha < 8:
                continue
            c = (*CYBER_BLUE, dot.alpha)
            ds = pygame.Surface((dot.size * 2, dot.size * 2), pygame.SRCALPHA)
            pygame.draw.circle(ds, c, (dot.size, dot.size), dot.size)
            self.screen.blit(ds, (int(dot.x) - dot.size, int(dot.y) - dot.size))

        # Scanline overlay
        self.screen.blit(self._scanline_surf, (0, 0))

    def _update_data_dots(self, dt: float) -> None:
        for dot in self._data_dots:
            dot.update(dt, self.height, self.width)

    # -- Main loop ------------------------------------------------------------

    def run(self) -> None:
        try:
            while True:
                if self.mode == "menu":
                    self._menu_loop()
                elif self.mode == "level_select":
                    self._level_select_loop()
                elif self.mode == "playing":
                    self._game_loop()
                elif self.mode == "game_over":
                    self._game_over_loop()
                elif self.mode == "training":
                    self._training_loop()
        except Exception as e:
            self.logger.error(f"Game crashed: {e}")
            raise
        finally:
            pygame.quit()

    # -- Main Menu ---------------------------------------------------

    def _menu_loop(self) -> None:
        buttons = [
            ("Start Game", lambda: setattr(self, 'mode', 'level_select')),
            ("AI Demo", self._start_ai_demo),
            ("Train AI", self._start_training),
            ("Exit", sys.exit),
        ]
        selected = 0
        float_t = 0.0

        while self.mode == "menu":
            dt = self.clock.tick(60) / 1000.0
            float_t += dt
            t_ms = pygame.time.get_ticks()
            self._update_data_dots(dt)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        selected = (selected - 1) % len(buttons)
                        self.audio.play('button')
                    elif event.key == pygame.K_DOWN:
                        selected = (selected + 1) % len(buttons)
                        self.audio.play('button')
                    elif event.key == pygame.K_RETURN:
                        self.audio.play('button')
                        buttons[selected][1]()
                    elif event.key == pygame.K_ESCAPE:
                        sys.exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = pygame.mouse.get_pos()
                    for i, (_, action) in enumerate(buttons):
                        rect = pygame.Rect(self.width // 2 - 170, 310 + i * 72, 340, 56)
                        if rect.collidepoint(mx, my):
                            self.audio.play('button')
                            action()

            self._draw_cyber_background(t_ms)

            # Decorative top lines
            pygame.draw.line(self.screen, (*CYBER_BLUE, 120), (60, 175), (self.width - 60, 175), 1)
            pygame.draw.line(self.screen, (*CYBER_PURPLE, 80), (120, 178), (self.width - 120, 178), 1)

            # Title
            title_y = 85 + int(math.sin(float_t) * 8)
            self._draw_neon_text(self.screen, "Lunar Rover Pushbox", self.huge_font,
                                 CYBER_BLUE, (self.width // 2, title_y), glow_r=2, center=True)

            subtitle_y = title_y + 82
            self._draw_neon_text(self.screen, "Q-Learning Reinforcement Learning Game",
                                 self.big_font, CYBER_PURPLE,
                                 (self.width // 2, subtitle_y), glow_r=1, center=True)

            # Course label
            tag = self.font.render("CDS524  Assignment 1", True, CYBER_DIM)
            self.screen.blit(tag, (self.width - tag.get_width() - 20, self.height - 35))

            # Rules card
            self._draw_rules_box()

            # Buttons
            mx, my = pygame.mouse.get_pos()
            for i, (text, _) in enumerate(buttons):
                rect = pygame.Rect(self.width // 2 - 170, 310 + i * 72, 340, 56)
                hover = rect.collidepoint(mx, my) or i == selected
                self._draw_neon_button(self.screen, rect, text, self.big_font,
                                       hover=hover, scan_t=t_ms)

            hint = self.font.render("↑↓ Select   Enter Confirm   Mouse Click", True, CYBER_DIM)
            self.screen.blit(hint, (self.width // 2 - hint.get_width() // 2, self.height - 35))

            pygame.display.flip()

    def _draw_rules_box(self) -> None:
        box_x, box_y = 52, 188
        box_w, box_h = self.width - 104, 112

        bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        pygame.draw.rect(bg, (*CYBER_PANEL, 210), bg.get_rect(), border_radius=12)
        self.screen.blit(bg, (box_x, box_y))

        rule_rect = pygame.Rect(box_x, box_y, box_w, box_h)
        self._draw_neon_rect(self.screen, rule_rect, CYBER_BORDER, radius=12, layers=2)

        rules = [
            "Goal: drive the blue rover and push the yellow box to the green target zone",
            "Obstacles: gray rocks block movement, dark craters are dangerous, rough terrain adds drag",
            "Controls: WASD / Arrow keys to move, Shift to boost, R restart, TAB toggle AI / Manual",
            "AI: Q-Learning learns an effective policy through trial and error",
        ]
        for i, rule in enumerate(rules):
            text = self.font.render(rule, True, CYBER_TEXT)
            self.screen.blit(text, (box_x + 18, box_y + 12 + i * 23))

    # -- Level Select ------------------------------------------------

    def _level_select_loop(self) -> None:
        levels = self.level_manager.get_all_level_status()
        selected = self.level_manager.current_level

        while self.mode == "level_select":
            dt = self.clock.tick(60) / 1000.0
            t_ms = pygame.time.get_ticks()
            self._update_data_dots(dt)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE or event.key == pygame.K_LEFT:
                        self.mode = "menu"
                        return
                    elif event.key == pygame.K_UP:
                        selected = max(0, selected - 1)
                        self.audio.play('button')
                    elif event.key == pygame.K_DOWN:
                        selected = min(len(levels) - 1, selected + 1)
                        self.audio.play('button')
                    elif event.key == pygame.K_RETURN:
                        if levels[selected]["unlocked"]:
                            self.level_manager.set_level(selected)
                            self._start_game(ai=False)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = pygame.mouse.get_pos()
                    for i, level in enumerate(levels):
                        rect = pygame.Rect(self.width // 2 - 260, 145 + i * 92, 520, 82)
                        if rect.collidepoint(mx, my) and level["unlocked"]:
                            self.audio.play('button')
                            self.level_manager.set_level(i)
                            self._start_game(ai=False)

            self._draw_cyber_background(t_ms)

            # Title
            self._draw_neon_text(self.screen, "Select Level", self.title_font,
                                 CYBER_BLUE, (self.width // 2, 55), glow_r=2, center=True)

            # Progress bar
            progress = self.level_manager.get_progress()
            pct = progress['percent'] / 100.0
            bar_x, bar_y, bar_w, bar_h = self.width // 2 - 240, 98, 480, 18
            pg_bg = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
            pygame.draw.rect(pg_bg, (*CYBER_PANEL, 200), pg_bg.get_rect(), border_radius=9)
            self.screen.blit(pg_bg, (bar_x, bar_y))
            if pct > 0:
                fill_w = int(bar_w * pct)
                fill_color = _lerp_color(CYBER_BLUE, CYBER_GREEN, pct)
                pygame.draw.rect(self.screen, fill_color,
                                 (bar_x, bar_y, fill_w, bar_h), border_radius=9)
            pygame.draw.rect(self.screen, CYBER_BORDER,
                             (bar_x, bar_y, bar_w, bar_h), 1, border_radius=9)
            prog_text = self.font.render(
                f"Progress  {progress['completed']} / {progress['total']}  levels ({progress['percent']:.0f}%)",
                True, CYBER_DIM)
            self.screen.blit(prog_text, (bar_x + bar_w + 12, bar_y))

            # Level cards
            mx, my = pygame.mouse.get_pos()
            for i, level in enumerate(levels):
                rect = pygame.Rect(self.width // 2 - 260, 145 + i * 92, 520, 82)
                hover = rect.collidepoint(mx, my) or i == selected
                locked = not level["unlocked"]

                # Background
                card_bg = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                bg_col = (CYBER_PANEL[0], CYBER_PANEL[1], CYBER_PANEL[2], 200)
                pygame.draw.rect(card_bg, bg_col, card_bg.get_rect(), border_radius=12)
                self.screen.blit(card_bg, rect.topleft)

                if locked:
                    pygame.draw.rect(self.screen, (45, 45, 55), rect, 2, border_radius=12)
                elif hover:
                    self._draw_neon_rect(self.screen, rect, CYBER_PURPLE, radius=12, layers=3)
                    # Scan effect
                    scan_x = rect.x + (t_ms // 4) % rect.width
                    ss = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                    pygame.draw.line(ss, (*CYBER_PURPLE, 60),
                                     (scan_x - rect.x, 0), (scan_x - rect.x, rect.height), 2)
                    self.screen.blit(ss, rect.topleft)
                else:
                    self._draw_neon_rect(self.screen, rect, CYBER_BORDER, radius=12, layers=1)

                # Left indicator
                if not locked:
                    ind_color = CYBER_PURPLE if hover else CYBER_BLUE
                    pygame.draw.rect(self.screen, ind_color,
                                     (rect.x + 6, rect.y + 10, 4, rect.height - 20),
                                     border_radius=2)

                # Level name
                if locked:
                    name_str = f"LOCKED  {i + 1}.  ???"
                    name_col = (80, 80, 100)
                else:
                    name_str = f"{i + 1}.  {level['name']}"
                    name_col = (255, 255, 255) if hover else CYBER_TEXT
                name_surf = self.big_font.render(name_str, True, name_col)
                self.screen.blit(name_surf, (rect.x + 22, rect.y + 10))

                # Description
                desc_col = CYBER_DIM if locked else (160, 180, 200)
                desc_surf = self.font.render(level["description"], True, desc_col)
                self.screen.blit(desc_surf, (rect.x + 22, rect.y + 52))

                # Success rate / lock hint
                if level.get("attempts", 0) > 0:
                    rate = level['success_rate']
                    rc = CYBER_GREEN if rate > 0.5 else CYBER_YELLOW
                    rate_surf = self.font.render(f"Success  {rate:.0%}", True, rc)
                    self.screen.blit(rate_surf, (rect.right - rate_surf.get_width() - 16, rect.y + 14))
                elif locked:
                    unlock_surf = self.font.render(
                        "Locked", True, (*CYBER_PINK, 180))
                    self.screen.blit(unlock_surf, (rect.right - unlock_surf.get_width() - 16, rect.y + 14))

            hint = self.font.render("↑↓ Select   Enter Start   ESC Back", True, CYBER_DIM)
            self.screen.blit(hint, (self.width // 2 - hint.get_width() // 2, self.height - 35))

            pygame.display.flip()

    # -- Game Setup --------------------------------------------------

    def _start_game(self, ai: bool = False) -> None:
        level = self.level_manager.get_current_level()
        cfg = LunarTrackConfig()

        self.env = LunarTrackEnv(cfg)
        self.env.cfg.max_steps = level.time_limit
        self.env.cfg.rock_count = level.rock_count
        self.env.cfg.crater_count = level.crater_count
        self.env.cfg.soft_ratio = level.soft_ratio

        self.ai_mode = ai
        self.episode_count = 0
        self.success_count = 0
        self.total_reward = 0.0
        self.particles.clear()

        if ai:
            model_path = Path("results/best_model.pkl")
            if model_path.exists():
                self.agent = QLearningAgent(self.env.obs_dim, self.env.n_actions)
                self.agent.load(str(model_path))
                self.logger.info(f"Loaded model: {model_path}")
            else:
                self.agent = None

        self.env.reset()
        self.mode = "playing"
        self.logger.info(f"Started game - Level: {level.name}, AI: {ai}")

    def _start_ai_demo(self) -> None:
        model_path = Path("results/best_model.pkl")
        if not model_path.exists():
            self._show_message("No trained model found!\nPlease train AI first.", duration=2)
            return
        self._start_game(ai=True)

    def _show_message(self, message: str, duration: float = 2) -> None:
        start_time = time.time()
        while time.time() - start_time < duration:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
            self._draw_cyber_background(pygame.time.get_ticks())
            lines = message.split('\n')
            for i, line in enumerate(lines):
                self._draw_neon_text(self.screen, line, self.big_font, CYBER_BLUE,
                                     (self.width // 2, self.height // 2 - 30 + i * 52),
                                     glow_r=2, center=True)
            pygame.display.flip()
            self.clock.tick(60)

    # -- Game Loop ---------------------------------------------------

    def _game_loop(self) -> None:
        assert self.env is not None
        start_time = time.time()
        last_info: dict = {}

        while self.mode == "playing":
            dt = self.clock.tick(60) / 1000.0
            self._update_data_dots(dt)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.mode = "menu"
                        return
                    elif event.key == pygame.K_r:
                        self.env.reset()
                        start_time = time.time()
                        self.particles.clear()
                    elif event.key == pygame.K_TAB:
                        self.ai_mode = not self.ai_mode
                        self.audio.play('button')

            action = self._get_action()

            if action in [6, 7, 8]:
                self.particles.emit_thrust(
                    self.env.rover.x, self.env.rover.y, self.env.rover.theta)

            prev_collision = self.env.collision_count
            obs, reward, terminated, truncated, info = self.env.step(action)
            last_info = info
            self.total_reward += reward

            if self.env.collision_count > prev_collision:
                self.audio.play('collision')
                self.particles.emit_collision(self.env.rover.x, self.env.rover.y)

            if terminated or truncated:
                elapsed = time.time() - start_time
                success = info.get("reason") == "success"

                if success:
                    self.audio.play('success')
                    self.particles.emit_success(self.env.goal.x, self.env.goal.y)
                    self.best_time = min(self.best_time, elapsed)
                else:
                    self.audio.play('fail')
                    self.particles.emit_fail(self.env.rover.x, self.env.rover.y)

                self.level_manager.record_attempt(success, elapsed)
                self.logger.log_episode(self.episode_count, self.total_reward, success, info)

                self.mode = "game_over"
                self.game_result = {
                    'success': success,
                    'reason': info.get("reason"),
                    'time': elapsed,
                    'reward': self.total_reward,
                    'steps': self.env.steps,
                    'level': self.level_manager.get_current_level().name,
                }
                return

            self.particles.update(dt)

            self.env.render(self.screen, self.font)
            self.particles.draw(self.screen, self._get_screen_transform())
            self._draw_game_hud(start_time, last_info)

            pygame.display.flip()

    def _get_action(self) -> int:
        if self.ai_mode:
            obs = self.env._get_obs()
            if self.agent:
                return self.agent.select_action(obs, training=False)
            return np.random.randint(self.env.n_actions)

        keys = pygame.key.get_pressed()
        throttle = 0
        turn = 1

        if keys[pygame.K_w] or keys[pygame.K_UP]:
            throttle = 1
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            throttle = 0
        if keys[pygame.K_LSHIFT] or keys[pygame.K_SPACE]:
            throttle = 2

        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            turn = 0
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            turn = 2

        return throttle * 3 + turn

    def _get_screen_transform(self):
        w, h = self.screen.get_size()
        margin = 50
        scale = min((w - 2 * margin) / self.env.cfg.world_w,
                    (h - 2 * margin) / self.env.cfg.world_h)
        ox = (w - self.env.cfg.world_w * scale) / 2
        oy = (h - self.env.cfg.world_h * scale) / 2

        def to_screen(x: float, y: float):
            return (int(ox + x * scale), int(oy + y * scale))

        return to_screen

    def _draw_game_hud(self, start_time: float, info: dict) -> None:
        """Draw game HUD (top bar + time bonus)."""
        # Top HUD bar
        hud_h = 46
        hud_surf = pygame.Surface((self.width, hud_h), pygame.SRCALPHA)
        pygame.draw.rect(hud_surf, (*CYBER_PANEL, 220), hud_surf.get_rect())
        self.screen.blit(hud_surf, (0, 0))
        pygame.draw.line(self.screen, CYBER_BORDER, (0, hud_h), (self.width, hud_h), 1)

        # Left: mode indicator and label
        mode_color = CYBER_GREEN if self.ai_mode else CYBER_YELLOW
        mode_text = "AI Control" if self.ai_mode else "Manual Control"
        pygame.draw.circle(self.screen, mode_color, (20, hud_h // 2), 6)
        mode_surf = self.big_font.render(mode_text, True, mode_color)
        self.screen.blit(mode_surf, (34, hud_h // 2 - mode_surf.get_height() // 2))

        # Center: level name
        level_name = self.level_manager.get_current_level().name
        lv_surf = self.big_font.render(level_name, True, CYBER_TEXT)
        self.screen.blit(lv_surf, (self.width // 2 - lv_surf.get_width() // 2,
                                    hud_h // 2 - lv_surf.get_height() // 2))

        # Right: timer bar + bonus estimate
        max_steps = self.env.cfg.max_steps
        time_remaining = info.get('time_remaining', max_steps)
        time_pct = time_remaining / max(max_steps, 1)

        bar_w, bar_h = 160, 12
        bar_x = self.width - bar_w - 14
        bar_y = hud_h // 2 - bar_h // 2

        pygame.draw.rect(self.screen, (20, 25, 50), (bar_x, bar_y, bar_w, bar_h), border_radius=6)
        if time_pct > 0:
            fill_col = _lerp_color(CYBER_PINK, CYBER_GREEN, time_pct)
            fill_w = int(bar_w * time_pct)
            pygame.draw.rect(self.screen, fill_col,
                             (bar_x, bar_y, fill_w, bar_h), border_radius=6)
            # Blink under 30%
            if time_pct < 0.3 and (pygame.time.get_ticks() // 300) % 2 == 0:
                pygame.draw.rect(self.screen, CYBER_PINK,
                                 (bar_x, bar_y, bar_w, bar_h), 2, border_radius=6)
        pygame.draw.rect(self.screen, CYBER_BORDER,
                         (bar_x, bar_y, bar_w, bar_h), 1, border_radius=6)

        bonus = info.get('time_bonus_estimate', 0.0)
        if time_pct > 0.6:
            bonus_col = CYBER_GREEN
        elif time_pct > 0.3:
            bonus_col = CYBER_BLUE
        else:
            bonus_col = CYBER_PINK
        bonus_surf = self.font.render(f"+{bonus:.0f}", True, bonus_col)
        self.screen.blit(bonus_surf, (bar_x - bonus_surf.get_width() - 8,
                                       hud_h // 2 - bonus_surf.get_height() // 2))

        # Bottom hint
        elapsed = time.time() - start_time
        hint_text = f"TAB Toggle Mode   R Restart   ESC Menu   {elapsed:.1f}s"
        hint_surf = self.font.render(hint_text, True, CYBER_DIM)
        self.screen.blit(hint_surf, (self.width // 2 - hint_surf.get_width() // 2,
                                      self.height - 26))

    # -- Game Over ---------------------------------------------------

    def _game_over_loop(self) -> None:
        result = self.game_result

        stats = [
            ("Level", result['level']),
            ("Result", "Mission Complete" if result['success'] else "Failed"),
            ("Reason", result['reason']),
            ("Time", f"{result['time']:.2f} s"),
            ("Total Reward", f"{result['reward']:+.1f}"),
            ("Steps", str(result['steps'])),
        ]

        buttons = [
            ("Play Again", lambda: self._start_game(ai=self.ai_mode)),
            ("Next Level", self._try_next_level),
            ("Main Menu", lambda: setattr(self, 'mode', 'menu')),
        ]
        selected = 0

        while self.mode == "game_over":
            dt = self.clock.tick(60) / 1000.0
            t_ms = pygame.time.get_ticks()
            self._update_data_dots(dt)
            self.particles.update(dt)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        selected = (selected - 1) % len(buttons)
                        self.audio.play('button')
                    elif event.key == pygame.K_DOWN:
                        selected = (selected + 1) % len(buttons)
                        self.audio.play('button')
                    elif event.key == pygame.K_RETURN:
                        self.audio.play('button')
                        buttons[selected][1]()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = pygame.mouse.get_pos()
                    for i, (_, action) in enumerate(buttons):
                        rect = pygame.Rect(self.width // 2 - 165, 490 + i * 68, 330, 54)
                        if rect.collidepoint(mx, my):
                            self.audio.play('button')
                            action()

            self._draw_cyber_background(t_ms)

            # Burst particles (success/failure)
            to_screen_fn = lambda x, y: (int(self.width // 2 + (x - 10) * 30),
                                          int(self.height // 2 + (y - 6) * 30))
            self.particles.draw(self.screen, to_screen_fn)

            # Large title
            if result['success']:
                title_str = "Level Cleared"
                title_col = CYBER_GREEN
            else:
                title_str = "Game Over"
                title_col = CYBER_PINK

            pulse = 1.0 + 0.04 * math.sin(t_ms * 0.005)
            title_font = self.huge_font
            self._draw_neon_text(self.screen, title_str, title_font,
                                 title_col, (self.width // 2, 90), glow_r=3, center=True)

            # Decorative line
            line_col = title_col
            pygame.draw.line(self.screen, line_col,
                             (self.width // 2 - 220, 148), (self.width // 2 + 220, 148), 1)

            # Stats card
            card_x = self.width // 2 - 215
            card_y = 162
            card_w, card_h = 430, 300

            card_bg = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
            pygame.draw.rect(card_bg, (*CYBER_PANEL, 220), card_bg.get_rect(), border_radius=14)
            self.screen.blit(card_bg, (card_x, card_y))
            card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
            self._draw_neon_rect(self.screen, card_rect,
                                 CYBER_GREEN if result['success'] else CYBER_PINK,
                                 radius=14, layers=2)

            for i, (label, value) in enumerate(stats):
                y = card_y + 22 + i * 44
                # Divider line
                if i > 0:
                    pygame.draw.line(self.screen, (*CYBER_BORDER, 80),
                                     (card_x + 20, y - 8), (card_x + card_w - 20, y - 8), 1)
                lbl_surf = self.font.render(label, True, CYBER_DIM)
                self.screen.blit(lbl_surf, (card_x + 24, y))
                val_col = (CYBER_GREEN if result['success'] else CYBER_PINK) if i == 1 else CYBER_TEXT
                val_surf = self.big_font.render(value, True, val_col)
                self.screen.blit(val_surf, (card_x + card_w - val_surf.get_width() - 24, y - 4))

            # Buttons
            mx, my = pygame.mouse.get_pos()
            for i, (text, _) in enumerate(buttons):
                rect = pygame.Rect(self.width // 2 - 165, 490 + i * 68, 330, 54)
                hover = rect.collidepoint(mx, my) or i == selected
                btn_col = (CYBER_GREEN if result['success'] else CYBER_PINK) if i == 0 else None
                self._draw_neon_button(self.screen, rect, text, self.big_font,
                                       hover=hover, color=btn_col if hover else None,
                                       scan_t=t_ms)

            pygame.display.flip()

    def _try_next_level(self) -> None:
        if self.level_manager.next_level():
            self._start_game(ai=self.ai_mode)
        else:
            self._show_message("Next level is locked.\nIncrease success rate on current level to unlock it.", duration=2)

    # -- Training ----------------------------------------------------

    def _start_training(self) -> None:
        cfg = LunarTrackConfig()
        self.env = LunarTrackEnv(cfg)
        self.agent = QLearningAgent(self.env.obs_dim, self.env.n_actions)
        self.episode_count = 0
        self.success_count = 0
        self.training_history = {
            'episodes': [], 'rewards': [], 'successes': [], 'epsilon': []
        }
        self.logger.info("Training started")
        self.mode = "training"

    def _training_loop(self) -> None:
        assert self.env is not None and self.agent is not None

        max_episodes = 1000
        eval_every = 50
        best_success_rate = 0.0
        recent_rewards: list = []
        recent_successes: list = []

        Path("results").mkdir(parents=True, exist_ok=True)
        render_counter = 0
        current_reward = 0.0

        while self.mode == "training" and self.episode_count < max_episodes:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.agent.save("results/best_model.pkl")
                    self.logger.save_stats()
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.agent.save("results/best_model.pkl")
                        self.logger.save_stats()
                        self.mode = "menu"
                        return
                    elif event.key == pygame.K_s:
                        self.agent.save("results/best_model.pkl")
                        self.audio.play('button')
                        self.logger.info("Model saved manually")
                    elif event.key == pygame.K_SPACE:
                        paused = True
                        while paused:
                            for e in pygame.event.get():
                                if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                                    paused = False
                            pygame.time.wait(50)

            obs, _ = self.env.reset()
            done = False
            episode_reward = 0.0

            while not done and self.mode == "training":
                action = self.agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                self.agent.learn(obs, action, reward, next_obs, done)
                obs = next_obs
                episode_reward += reward

            self.episode_count += 1
            render_counter += 1
            current_reward = episode_reward

            recent_rewards.append(episode_reward)
            if len(recent_rewards) > eval_every:
                recent_rewards.pop(0)

            success = info.get("reason") == "success"
            recent_successes.append(1 if success else 0)
            if len(recent_successes) > eval_every:
                recent_successes.pop(0)

            self.training_history['episodes'].append(self.episode_count)
            self.training_history['rewards'].append(episode_reward)
            self.training_history['successes'].append(success)
            self.training_history['epsilon'].append(self.agent.epsilon)

            self.logger.log_episode(self.episode_count, episode_reward, success, info)

            if self.episode_count % eval_every == 0:
                success_rate = sum(recent_successes) / len(recent_successes)
                self.logger.log_training_progress(self.episode_count, self.agent.epsilon,
                                                  len(self.agent.q_table))
                if success_rate > best_success_rate:
                    best_success_rate = success_rate
                    self.agent.save("results/best_model.pkl")
                    self.logger.info(f"New best model: success_rate={success_rate:.1%}")

            if render_counter >= 5 or self.episode_count >= max_episodes:
                self._draw_training_screen(current_reward)
                pygame.display.flip()
                render_counter = 0

            self.clock.tick(60)

        self.agent.save("results/best_model.pkl")
        self.logger.save_stats()
        np.savez("results/training_history.npz", **self.training_history)

        summary = self.logger.get_summary()
        self.logger.info(f"Training completed: {summary}")

        self._show_training_complete()

    def _draw_training_screen(self, current_reward: float) -> None:
        t_ms = pygame.time.get_ticks()
        self._draw_cyber_background(t_ms)

        # Title
        self._draw_neon_text(self.screen, "Training AI Policy...",
                             self.title_font, CYBER_PURPLE, (30, 22), glow_r=2)

        # Progress bar
        progress = self.episode_count / 1000
        bar_w, bar_h = 420, 22
        bar_x, bar_y = 30, 88

        bg_bar = pygame.Surface((bar_w, bar_h), pygame.SRCALPHA)
        pygame.draw.rect(bg_bar, (*CYBER_PANEL, 200), bg_bar.get_rect(), border_radius=10)
        self.screen.blit(bg_bar, (bar_x, bar_y))

        if progress > 0:
            fill_col = _lerp_color(CYBER_BLUE, CYBER_GREEN, progress)
            pygame.draw.rect(self.screen, fill_col,
                             (bar_x, bar_y, int(bar_w * progress), bar_h), border_radius=10)

        bar_rect = pygame.Rect(bar_x, bar_y, bar_w, bar_h)
        self._draw_neon_rect(self.screen, bar_rect, CYBER_BLUE, radius=10, layers=1)

        pg_text = self.font.render(
            f"Training Progress: {self.episode_count} / 1000  ({progress:.1%})", True, CYBER_TEXT)
        self.screen.blit(pg_text, (bar_x, bar_y + bar_h + 6))

        # Stats
        stats_y = 140
        stats = [
            (f"Exploration (ε): {self.agent.epsilon:.3f}", CYBER_PURPLE),
            (f"Current Reward: {current_reward:+.1f}", CYBER_BLUE),
            (f"Learning Steps: {self.agent.steps}", CYBER_TEXT),
            (f"Q-table States: {len(self.agent.q_table)}", CYBER_TEXT),
        ]
        for i, (stat, col) in enumerate(stats):
            self._draw_neon_text(self.screen, stat, self.font, col,
                                 (30, stats_y + i * 30), glow_r=1)

        # Learning curves
        if len(self.training_history['episodes']) > 10:
            self._draw_learning_curves()

        hint = self.font.render("SPACE Pause   S Save   ESC Exit", True, CYBER_DIM)
        self.screen.blit(hint, (30, self.height - 35))

    def _draw_learning_curves(self) -> None:
        chart_x, chart_y = 460, 80
        chart_w, chart_h = 540, 320

        # Chart background
        chart_bg = pygame.Surface((chart_w, chart_h), pygame.SRCALPHA)
        pygame.draw.rect(chart_bg, (*CYBER_PANEL, 210), chart_bg.get_rect(), border_radius=12)
        self.screen.blit(chart_bg, (chart_x, chart_y))

        chart_rect = pygame.Rect(chart_x, chart_y, chart_w, chart_h)
        self._draw_neon_rect(self.screen, chart_rect, CYBER_BORDER, radius=12, layers=1)

        # Title
        self._draw_neon_text(self.screen, "Learning Curve (Last 100 Episodes)",
                             self.font, CYBER_BLUE, (chart_x + 12, chart_y + 8), glow_r=1)

        episodes = self.training_history['episodes'][-100:]
        rewards = self.training_history['rewards'][-100:]

        if len(episodes) < 2:
            return

        max_r = max(abs(max(rewards)), abs(min(rewards)), 80)

        # Zero line
        zero_y = chart_y + chart_h // 2
        pygame.draw.line(self.screen, (*CYBER_BORDER, 100),
                         (chart_x + 40, zero_y), (chart_x + chart_w - 20, zero_y), 1)

        # Reward curve
        points = []
        for i, rew in enumerate(rewards):
            x = chart_x + 40 + (i / len(rewards)) * (chart_w - 60)
            y = chart_y + chart_h // 2 - (rew / max_r) * (chart_h // 2 - 35)
            points.append((int(x), int(y)))

        if len(points) > 1:
            pygame.draw.lines(self.screen, CYBER_BLUE, False, points, 2)

        # Epsilon curve (right axis)
        epsilons = self.training_history['epsilon'][-100:]
        if len(epsilons) > 1:
            eps_points = []
            for i, eps in enumerate(epsilons):
                x = chart_x + 40 + (i / len(epsilons)) * (chart_w - 60)
                y = chart_y + 30 + eps * (chart_h - 55)
                eps_points.append((int(x), int(y)))
            pygame.draw.lines(self.screen, (*CYBER_PURPLE, 160), False, eps_points, 1)

        # Success rate
        recent = self.training_history['successes'][-50:]
        if recent:
            sr = sum(recent) / len(recent)
            sr_col = CYBER_GREEN if sr > 0.5 else CYBER_YELLOW
            sr_surf = self.font.render(f"Success Rate (Last 50): {sr:.1%}", True, sr_col)
            self.screen.blit(sr_surf, (chart_x + 12, chart_y + chart_h - 28))

    def _show_training_complete(self) -> None:
        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
                elif event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                    waiting = False
                    self.mode = "menu"

            t_ms = pygame.time.get_ticks()
            self._draw_cyber_background(t_ms)

            self._draw_neon_text(self.screen, "Training Complete",
                                 self.huge_font, CYBER_GREEN,
                                 (self.width // 2, 180), glow_r=3, center=True)

            summary = self.logger.get_summary()
            info_lines = [
                f"Total Episodes: {summary.get('total_episodes', 0)}",
                f"Successful Runs: {summary.get('total_successes', 0)}",
                f"Final Success Rate: {summary.get('success_rate', 0):.1%}",
                f"Average Reward: {summary.get('avg_reward', 0):.1f}",
                f"Q-table States: {len(self.agent.q_table)}",
                "Model saved  ->  results/best_model.pkl",
            ]

            card_w, card_h = 480, len(info_lines) * 48 + 30
            card_x = self.width // 2 - card_w // 2
            card_y = 260
            card_bg = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
            pygame.draw.rect(card_bg, (*CYBER_PANEL, 210), card_bg.get_rect(), border_radius=14)
            self.screen.blit(card_bg, (card_x, card_y))
            card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
            self._draw_neon_rect(self.screen, card_rect, CYBER_GREEN, radius=14, layers=2)

            for i, line in enumerate(info_lines):
                self._draw_neon_text(self.screen, line, self.big_font,
                                     CYBER_TEXT if i < 5 else CYBER_GREEN,
                                     (self.width // 2, card_y + 24 + i * 48),
                                     glow_r=1, center=True)

            hint = self.font.render("Click or press any key to return to main menu", True, CYBER_DIM)
            hint_rect = hint.get_rect(center=(self.width // 2, self.height - 35))
            self.screen.blit(hint, hint_rect)

            pygame.display.flip()
            self.clock.tick(60)


def main():
    game = GameUI()
    game.run()


if __name__ == "__main__":
    main()
