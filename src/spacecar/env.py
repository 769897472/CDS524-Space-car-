"""游戏环境 - 月球车推箱子（满分版）"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .config import LunarTrackConfig


@dataclass
class CircleBody:
    """圆形物体"""
    x: float
    y: float
    r: float


@dataclass
class RoverState:
    """月球车状态"""
    x: float
    y: float
    theta: float  # 朝向角度
    v: float      # 速度


@dataclass  
class BoxState:
    """箱子状态"""
    x: float
    y: float
    vx: float
    vy: float


class LunarTrackEnv:
    """月球车推箱子环境 - 动作游戏风格"""
    
    def __init__(self, config: LunarTrackConfig | None = None) -> None:
        self.cfg = config or LunarTrackConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        
        self.action_map = self.cfg.action_map
        self.action_labels = self.cfg.action_labels
        self.n_actions = self.cfg.action_dim
        self.obs_dim = self.cfg.obs_dim
        
        # 地图元素
        self.craters: List[CircleBody] = []
        self.rocks: List[CircleBody] = []
        self.terrain_grid: np.ndarray = np.zeros((4, 6), dtype=np.int32)
        
        # 游戏状态
        self.rover = RoverState(0.0, 0.0, 0.0, 0.0)
        self.box = BoxState(0.0, 0.0, 0.0, 0.0)
        self.goal = CircleBody(0.0, 0.0, self.cfg.box_goal_radius)
        
        self.steps = 0
        self.episode_return = 0.0
        self.last_reward = 0.0
        self.last_reason = "running"
        self.collision_count = 0
        
        # 用于计算进度
        self.prev_box_goal_dist = 0.0
        self.prev_rover_box_dist = 0.0
        self.last_action = 1
        
        # 记录最短距离（用于评估）
        self.min_box_goal_dist = float('inf')
        self.push_count = 0  # 推动次数
        self.track_history: deque = deque(maxlen=40)  # 轮胎痕迹

    def reset(self) -> Tuple[np.ndarray, dict]:
        """重置环境"""
        self.steps = 0
        self.episode_return = 0.0
        self.last_reward = 0.0
        self.last_reason = "running"
        self.collision_count = 0
        self.push_count = 0
        self.last_action = 1
        self.track_history.clear()
        
        # 生成地图
        self._generate_terrain()
        self._place_goal_box_rover()
        self._generate_craters()
        self._generate_rocks()
        
        # 记录初始距离
        self.prev_box_goal_dist = self._dist(self.box.x, self.box.y, self.goal.x, self.goal.y)
        self.prev_rover_box_dist = self._dist(self.rover.x, self.rover.y, self.box.x, self.box.y)
        self.min_box_goal_dist = self.prev_box_goal_dist
        
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """执行动作 - 动作游戏风格的奖励设计"""
        self.last_action = action
        throttle, turn = self.action_map[action]
        
        # 更新月球车物理
        dt = self.cfg.dt
        terrain = self._get_terrain_at(self.rover.x, self.rover.y)
        
        # 加速度和转向
        self.rover.v += dt * (throttle * self.cfg.rover_max_accel * terrain.friction 
                              - terrain.drag * self.rover.v)
        self.rover.v = max(-0.5, min(self.cfg.rover_max_speed, self.rover.v))
        self.rover.theta += dt * turn * self.cfg.rover_turn_rate
        
        # 移动并处理碰撞
        new_x = self.rover.x + math.cos(self.rover.theta) * self.rover.v * dt
        new_y = self.rover.y + math.sin(self.rover.theta) * self.rover.v * dt
        collision = self._move_rover(new_x, new_y)
        if collision:
            self.collision_count += 1
        
        # 处理车与箱子的接触
        pushing = self._handle_rover_box_contact()
        if pushing:
            self.push_count += 1
        
        # 更新箱子
        self._update_box()

        # 记录轮胎痕迹
        self.track_history.append((self.rover.x, self.rover.y))
        
        # 计算奖励（创新的奖励设计）
        reward = self._compute_reward(collision, pushing)
        
        self.steps += 1
        
        # 检查终止条件
        terminated = False
        truncated = False
        reason = "running"
        
        box_goal_dist = self._dist(self.box.x, self.box.y, self.goal.x, self.goal.y)
        self.min_box_goal_dist = min(self.min_box_goal_dist, box_goal_dist)
        
        if box_goal_dist <= self.goal.r:
            terminated = True
            reason = "success"
            # 时间奖励：越快完成奖励越高
            time_bonus = max(0, (self.cfg.max_steps - self.steps) * 0.5)
            reward += self.cfg.success_bonus + time_bonus
        elif self._box_in_crater():
            terminated = True
            reason = "box_fell"
            reward += self.cfg.fail_penalty
        elif self.steps >= self.cfg.max_steps:
            truncated = True
            reason = "timeout"
            # 鼓励接近目标
            proximity_bonus = (self.prev_box_goal_dist - box_goal_dist) * 5
            reward += proximity_bonus
        
        self.last_reward = reward
        self.episode_return += reward
        self.last_reason = reason
        self.prev_box_goal_dist = box_goal_dist
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _compute_reward(self, collision: bool, pushing: bool) -> float:
        """计算奖励 - 创新的奖励设计（参考Tank War的威胁度概念）"""
        reward = 0.0
        
        # 1. 基础存活奖励（鼓励尽快完成任务）
        reward -= 0.1
        
        # 2. 箱子向目标移动的奖励（核心奖励）
        box_goal_dist = self._dist(self.box.x, self.box.y, self.goal.x, self.goal.y)
        box_progress = self.prev_box_goal_dist - box_goal_dist
        reward += self.cfg.reward_box_progress * box_progress
        
        # 3. 车向箱子移动的奖励（鼓励接近箱子）
        rover_box_dist = self._dist(self.rover.x, self.rover.y, self.box.x, self.box.y)
        rover_progress = self.prev_rover_box_dist - rover_box_dist
        reward += self.cfg.reward_rover_box_progress * rover_progress
        
        # 4. 推动奖励（鼓励推动箱子）
        if pushing:
            reward += 2.0
        
        # 5. 朝向奖励（鼓励面向箱子）
        target_angle = math.atan2(self.box.y - self.rover.y, 
                                 self.box.x - self.rover.x)
        heading_diff = abs(self._angle_diff(target_angle, self.rover.theta))
        heading_reward = (math.pi - heading_diff) / math.pi  # 0到1
        reward += 0.5 * heading_reward
        
        # 6. 碰撞惩罚
        if collision:
            reward -= self.cfg.penalty_collision
        
        # 7. 能量惩罚（鼓励高效移动）
        reward -= self.cfg.penalty_energy * abs(self.rover.v)
        
        # 8. 边界惩罚（鼓励在地图中央活动）
        margin = 1.0
        if (self.rover.x < margin or self.rover.x > self.cfg.world_w - margin or
            self.rover.y < margin or self.rover.y > self.cfg.world_h - margin):
            reward -= 0.5
        
        return reward

    def _generate_terrain(self) -> None:
        """随机生成地形"""
        self.terrain_grid = self.rng.choice([0, 1], size=(4, 6), p=[0.7, 0.3])
        self.terrain_grid[:, :2] = 0
        self.terrain_grid[:, -2:] = 0

    def _place_goal_box_rover(self) -> None:
        """放置目标、箱子和月球车（随机化位置增加重玩性）"""
        ww, wh = self.cfg.world_w, self.cfg.world_h

        # 目标：右侧区域，小幅随机偏移
        goal_x = ww - 2.0 + self.rng.uniform(-0.5, 0.5)
        goal_y = wh / 2 + self.rng.uniform(-1.5, 1.5)
        self.goal = CircleBody(x=goal_x, y=goal_y, r=self.cfg.box_goal_radius)

        # 月球车和箱子：rejection sampling 保证合理间距
        rover_x, rover_y = 2.0, wh / 2
        box_x, box_y = ww / 2, wh / 2
        for _ in range(20):
            rover_x = float(self.rng.uniform(1.5, 4.5))
            rover_y = float(self.rng.uniform(1.5, wh - 1.5))
            box_x = float(self.rng.uniform(5.0, 12.0))
            box_y = float(self.rng.uniform(1.5, wh - 1.5))
            if (math.hypot(rover_x - box_x, rover_y - box_y) > 2.0
                    and math.hypot(rover_x - goal_x, rover_y - goal_y) > 2.5
                    and math.hypot(box_x - goal_x, box_y - goal_y) > 2.5):
                break

        self.box = BoxState(x=box_x, y=box_y, vx=0.0, vy=0.0)
        self.rover = RoverState(
            x=rover_x,
            y=rover_y,
            theta=math.atan2(box_y - rover_y, box_x - rover_x),
            v=0.0,
        )

    def _generate_craters(self) -> None:
        """生成陨石坑"""
        self.craters = []
        for _ in range(self.cfg.crater_count):
            r = self.rng.uniform(self.cfg.crater_radius_min, 
                                self.cfg.crater_radius_max)
            x = self.rng.uniform(r + 1, self.cfg.world_w - r - 1)
            y = self.rng.uniform(r + 1, self.cfg.world_h - r - 1)
            
            if (self._dist(x, y, self.rover.x, self.rover.y) > 3 and
                self._dist(x, y, self.goal.x, self.goal.y) > 2 and
                self._dist(x, y, self.box.x, self.box.y) > 2):
                self.craters.append(CircleBody(x, y, r))

    def _generate_rocks(self) -> None:
        """生成岩石障碍"""
        self.rocks = []
        for _ in range(self.cfg.rock_count):
            r = self.rng.uniform(self.cfg.rock_radius_min, 
                                self.cfg.rock_radius_max)
            x = self.rng.uniform(r + 0.5, self.cfg.world_w - r - 0.5)
            y = self.rng.uniform(r + 0.5, self.cfg.world_h - r - 0.5)
            
            if (self._dist(x, y, self.rover.x, self.rover.y) > 2 and
                self._dist(x, y, self.goal.x, self.goal.y) > 1.5 and
                self._dist(x, y, self.box.x, self.box.y) > 1.5 and
                all(self._dist(x, y, c.x, c.y) > r + c.r for c in self.craters)):
                self.rocks.append(CircleBody(x, y, r))

    def _move_rover(self, new_x: float, new_y: float) -> bool:
        """移动月球车，返回是否发生碰撞"""
        collision = False
        r = self.cfg.rover_radius
        
        # 边界检查
        orig_x, orig_y = new_x, new_y
        new_x = max(r, min(self.cfg.world_w - r, new_x))
        new_y = max(r, min(self.cfg.world_h - r, new_y))
        if new_x != orig_x or new_y != orig_y:
            collision = True
        
        # 岩石碰撞
        for rock in self.rocks:
            d = self._dist(new_x, new_y, rock.x, rock.y)
            if d < r + rock.r:
                collision = True
                nx, ny = self._normalize(new_x - rock.x, new_y - rock.y)
                new_x = rock.x + nx * (r + rock.r)
                new_y = rock.y + ny * (r + rock.r)
                self.rover.v *= 0.5
        
        # 陨石坑减速
        for crater in self.craters:
            if self._dist(new_x, new_y, crater.x, crater.y) < crater.r * 0.8:
                self.rover.v *= 0.7
        
        self.rover.x = new_x
        self.rover.y = new_y
        return collision

    def _handle_rover_box_contact(self) -> bool:
        """处理月球车推动箱子，返回是否在推动"""
        d = self._dist(self.rover.x, self.rover.y, self.box.x, self.box.y)
        min_d = self.cfg.rover_radius + self.cfg.box_radius
        
        if d < min_d + 0.05:
            nx, ny = self._normalize(self.box.x - self.rover.x, 
                                     self.box.y - self.rover.y)
            overlap = min_d - d
            if overlap > 0:
                self.rover.x -= nx * overlap * 0.3
                self.rover.y -= ny * overlap * 0.3
                self.box.x += nx * overlap * 0.7
                self.box.y += ny * overlap * 0.7
            
            push = max(0, self.rover.v) * 0.8
            alignment = max(0, math.cos(self.rover.theta - math.atan2(ny, nx)))
            push *= (0.4 + 0.6 * alignment)
            self.box.vx += nx * push
            self.box.vy += ny * push
            self.rover.v *= 0.9
            return push > 0.1
        return False

    def _update_box(self) -> None:
        """更新箱子物理"""
        dt = self.cfg.dt
        terrain = self._get_terrain_at(self.box.x, self.box.y)
        
        self.box.vx *= 1 - terrain.drag * dt
        self.box.vy *= 1 - terrain.drag * dt
        
        new_x = self.box.x + self.box.vx * dt
        new_y = self.box.y + self.box.vy * dt
        r = self.cfg.box_radius
        
        # 边界检查
        if new_x < r:
            new_x, self.box.vx = r, -self.box.vx * 0.3
        elif new_x > self.cfg.world_w - r:
            new_x, self.box.vx = self.cfg.world_w - r, -self.box.vx * 0.3
        if new_y < r:
            new_y, self.box.vy = r, -self.box.vy * 0.3
        elif new_y > self.cfg.world_h - r:
            new_y, self.box.vy = self.cfg.world_h - r, -self.box.vy * 0.3
        
        # 岩石碰撞
        for rock in self.rocks:
            d = self._dist(new_x, new_y, rock.x, rock.y)
            if d < r + rock.r:
                nx, ny = self._normalize(new_x - rock.x, new_y - rock.y)
                new_x = rock.x + nx * (r + rock.r)
                new_y = rock.y + ny * (r + rock.r)
                vn = self.box.vx * nx + self.box.vy * ny
                self.box.vx -= vn * nx
                self.box.vy -= vn * ny
        
        self.box.x = new_x
        self.box.y = new_y

    def _box_in_crater(self) -> bool:
        """检查箱子是否掉进陨石坑"""
        for crater in self.craters:
            if self._dist(self.box.x, self.box.y, crater.x, crater.y) < crater.r * 0.7:
                return True
        return False

    def _get_terrain_at(self, x: float, y: float):
        """获取位置的地形"""
        col = int(np.clip(x / self.cfg.world_w * 6, 0, 5))
        row = int(np.clip(y / self.cfg.world_h * 4, 0, 3))
        terrain_id = self.terrain_grid[row, col]
        return self.cfg.terrains[int(terrain_id)]

    def _get_obs(self) -> np.ndarray:
        """获取观测值 (7维)"""
        dx_goal = (self.goal.x - self.rover.x) / self.cfg.world_w
        dy_goal = (self.goal.y - self.rover.y) / self.cfg.world_h
        dx_box = (self.box.x - self.rover.x) / self.cfg.world_w
        dy_box = (self.box.y - self.rover.y) / self.cfg.world_h
        
        target_angle = math.atan2(self.box.y - self.rover.y, 
                                 self.box.x - self.rover.x)
        heading_err = self._angle_diff(target_angle, self.rover.theta) / math.pi
        
        v_norm = self.rover.v / self.cfg.rover_max_speed
        
        # 到最近障碍物的距离
        min_dist = min(
            self.rover.x, self.cfg.world_w - self.rover.x,
            self.rover.y, self.cfg.world_h - self.rover.y,
            *(self._dist(self.rover.x, self.rover.y, r.x, r.y) - r.r 
              for r in self.rocks),
            *(self._dist(self.rover.x, self.rover.y, c.x, c.y) - c.r 
              for c in self.craters)
        )
        dist_norm = min(min_dist / 3.0, 1.0)
        
        return np.clip([dx_goal, dy_goal, dx_box, dy_box, 
                       heading_err, v_norm, dist_norm], -1, 1).astype(np.float32)

    def _get_info(self) -> dict:
        """获取额外信息"""
        time_remaining = self.cfg.max_steps - self.steps
        return {
            "steps": self.steps,
            "return": self.episode_return,
            "box_goal_dist": self._dist(self.box.x, self.box.y,
                                        self.goal.x, self.goal.y),
            "rover_box_dist": self._dist(self.rover.x, self.rover.y,
                                         self.box.x, self.box.y),
            "collision_count": self.collision_count,
            "push_count": self.push_count,
            "reason": self.last_reason,
            "time_remaining": time_remaining,
            "time_bonus_estimate": max(0.0, time_remaining * 0.5),
        }

    @staticmethod
    def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
        return math.hypot(x1 - x2, y1 - y2)

    @staticmethod
    def _normalize(dx: float, dy: float) -> Tuple[float, float]:
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return 1.0, 0.0
        return dx / d, dy / d

    @staticmethod
    def _angle_diff(a1: float, a2: float) -> float:
        """计算两个角度的最小差值"""
        diff = a1 - a2
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff

    # ============ 渲染 ============

    def render(self, surface, font) -> None:
        """渲染游戏画面（赛博朋克风格）"""
        import pygame

        w, h = surface.get_size()
        margin = 50
        scale = min((w - 2 * margin) / self.cfg.world_w,
                    (h - 2 * margin) / self.cfg.world_h)
        ox = (w - self.cfg.world_w * scale) / 2
        oy = (h - self.cfg.world_h * scale) / 2

        def to_screen(x: float, y: float) -> Tuple[int, int]:
            return (int(ox + x * scale), int(oy + y * scale))

        # 背景
        surface.fill((5, 8, 18))

        # 地形
        cell_w = self.cfg.world_w / 6
        cell_h = self.cfg.world_h / 4
        for row in range(4):
            for col in range(6):
                tid = self.terrain_grid[row, col]
                base = self.cfg.terrains[int(tid)].color
                color = (max(0, base[0] - 15), max(0, base[1] - 10), max(0, base[2] - 5))
                x0, y0 = col * cell_w, row * cell_h
                rect = pygame.Rect(to_screen(x0, y0),
                                   (int(cell_w * scale) + 1, int(cell_h * scale) + 1))
                pygame.draw.rect(surface, color, rect)

        # 边界
        border_rect = pygame.Rect(to_screen(0, 0),
                                  (int(self.cfg.world_w * scale),
                                   int(self.cfg.world_h * scale)))
        pygame.draw.rect(surface, (0, 100, 170), border_rect, 2)

        # 轮胎痕迹
        if self.track_history:
            n = len(self.track_history)
            for i, (tx, ty) in enumerate(self.track_history):
                age = (i + 1) / n
                alpha = int(age * 60)
                if alpha < 6:
                    continue
                tr = max(1, int(scale * 0.10))
                tsx, tsy = to_screen(tx, ty)
                ts = pygame.Surface((tr * 2 + 2, tr * 2 + 2), pygame.SRCALPHA)
                pygame.draw.circle(ts, (50, 45, 40, alpha), (tr + 1, tr + 1), tr)
                surface.blit(ts, (tsx - tr - 1, tsy - tr - 1))

        # 陨石坑
        for crater in self.craters:
            cx, cy = to_screen(crater.x, crater.y)
            r = int(crater.r * scale)
            pygame.draw.circle(surface, (28, 22, 18), (cx, cy), r)
            pygame.draw.circle(surface, (52, 45, 38), (cx, cy), int(r * 0.7))
            pygame.draw.circle(surface, (0, 80, 130), (cx, cy), r, 2)

        # 岩石
        for rock in self.rocks:
            rx2, ry2 = to_screen(rock.x, rock.y)
            r = max(3, int(rock.r * scale))
            pygame.draw.circle(surface, (85, 92, 102), (rx2, ry2), r)
            pygame.draw.circle(surface, (125, 138, 152), (rx2 - r // 3, ry2 - r // 3), r // 2)
            pygame.draw.circle(surface, (0, 140, 200), (rx2, ry2), r, 1)

        # 目标区域（箱子靠近时脉冲发光）
        box_goal_dist = math.hypot(self.box.x - self.goal.x, self.box.y - self.goal.y)
        box_prox = max(0.0, min(1.0, 1.0 - (box_goal_dist - self.goal.r) / (self.goal.r * 4)))

        gx, gy = to_screen(self.goal.x, self.goal.y)
        gr = int(self.goal.r * scale)
        t_ms = pygame.time.get_ticks()
        pulse_scale = 1.0 + (0.10 + box_prox * 0.12) * math.sin(t_ms * (0.004 + box_prox * 0.008))
        gr_p = max(gr, int(gr * pulse_scale))

        glow_r = int(gr * 3.5)
        glow_alpha = int(45 + box_prox * 90)
        glow = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
        goal_g = int(200 + box_prox * 55)
        pygame.draw.circle(glow, (0, goal_g, 130, glow_alpha), (glow_r, glow_r), glow_r)
        surface.blit(glow, (gx - glow_r, gy - glow_r))

        goal_color = (0, int(200 + box_prox * 55), 130)
        pygame.draw.circle(surface, goal_color, (gx, gy), gr_p, 3)
        if box_prox > 0.5:
            pygame.draw.circle(surface, (0, 255, 190), (gx, gy), int(gr_p * 0.55), 2)

        # 箱子（颜色随靠近目标从黄→橙→绿渐变）
        bx, by = to_screen(self.box.x, self.box.y)
        br = max(4, int(self.cfg.box_radius * scale))

        if box_prox < 0.5:
            t2 = box_prox * 2
            box_color = (int(210 + 45 * t2), int(180 - 50 * t2), int(100 - 50 * t2))
            box_border = (int(250 + 5 * t2), int(230 - 50 * t2), int(160 - 60 * t2))
        else:
            t2 = (box_prox - 0.5) * 2
            box_color = (int(255 - 175 * t2), int(130 + 90 * t2), int(50 + 70 * t2))
            box_border = (int(255 - 105 * t2), int(180 + 75 * t2), int(100 + 80 * t2))

        pygame.draw.rect(surface, box_color,
                         (bx - br, by - br, 2 * br, 2 * br), border_radius=4)
        pygame.draw.rect(surface, box_border,
                         (bx - br, by - br, 2 * br, 2 * br), 2, border_radius=4)
        xm = (max(0, int(box_color[0] * 0.62)), max(0, int(box_color[1] * 0.62)),
              max(0, int(box_color[2] * 0.62)))
        pygame.draw.line(surface, xm, (bx - br + 3, by - br + 3), (bx + br - 3, by + br - 3), 2)
        pygame.draw.line(surface, xm, (bx + br - 3, by - br + 3), (bx - br + 3, by + br - 3), 2)

        if box_prox > 0.6:
            bg_alpha = int((box_prox - 0.6) / 0.4 * 120)
            bg = pygame.Surface((br * 4, br * 4), pygame.SRCALPHA)
            pygame.draw.circle(bg, (0, 230, 130, bg_alpha), (br * 2, br * 2), br * 2)
            surface.blit(bg, (bx - br * 2, by - br * 2))

        # 月球车
        rx, ry = to_screen(self.rover.x, self.rover.y)
        rr = max(5, int(self.cfg.rover_radius * scale))

        glow_r2 = rr + 5
        rover_glow = pygame.Surface((glow_r2 * 2, glow_r2 * 2), pygame.SRCALPHA)
        pygame.draw.circle(rover_glow, (0, 160, 255, 55), (glow_r2, glow_r2), glow_r2)
        surface.blit(rover_glow, (rx - glow_r2, ry - glow_r2))

        pygame.draw.circle(surface, (10, 80, 160), (rx, ry), rr)
        pygame.draw.circle(surface, (0, 180, 255), (rx, ry), rr, 2)
        pygame.draw.circle(surface, (120, 230, 255), (rx, ry), rr - 3, 1)

        dx = int(math.cos(self.rover.theta) * rr * 1.35)
        dy = int(math.sin(self.rover.theta) * rr * 1.35)
        pygame.draw.line(surface, (255, 220, 0), (rx, ry), (rx + dx, ry + dy), 3)
        pygame.draw.circle(surface, (255, 80, 0), (rx + dx, ry + dy), 3)

        # HUD
        self._draw_hud(surface, font, w, h)

    def _draw_hud(self, surface, font, w: int, h: int) -> None:
        """绘制HUD信息面板（赛博风格）"""
        import pygame

        time_pct = 1.0 - (self.steps / max(self.cfg.max_steps, 1))
        if time_pct > 0.6:
            step_color = (0, 220, 140)
        elif time_pct > 0.3:
            step_color = (0, 180, 255)
        else:
            step_color = (255, 60, 100)

        lines = [
            (f"Steps: {self.steps}/{self.cfg.max_steps}", step_color),
            (f"Reward: {self.last_reward:+.1f}  Total: {self.episode_return:+.0f}", (180, 220, 255)),
            (f"Box->Goal: {self.prev_box_goal_dist:.2f}m", (0, 210, 170)),
            (f"Collisions: {self.collision_count}  Pushes: {self.push_count}",
             (255, 70, 100) if self.collision_count > 0 else (150, 200, 230)),
            (f"Action: {self.action_labels[self.last_action]}", (140, 150, 210)),
        ]

        panel_h = len(lines) * 22 + 16
        panel = pygame.Surface((255, panel_h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (4, 6, 28, 215), panel.get_rect(), border_radius=8)
        pygame.draw.rect(panel, (0, 110, 200, 190), panel.get_rect(), 1, border_radius=8)
        surface.blit(panel, (8, 8))

        for i, (line, color) in enumerate(lines):
            text = font.render(line, True, color)
            surface.blit(text, (15, 15 + i * 22))
