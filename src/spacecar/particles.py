"""粒子效果系统"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pygame


@dataclass
class Particle:
    """粒子"""
    x: float
    y: float
    vx: float
    vy: float
    life: float  # 0-1
    color: Tuple[int, int, int]
    size: float
    decay: float


class ParticleSystem:
    """粒子系统"""
    
    def __init__(self) -> None:
        self.particles: List[Particle] = []
    
    def update(self, dt: float) -> None:
        """更新所有粒子"""
        for p in self.particles:
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 20 * dt  # 重力
            p.life -= p.decay * dt
            p.size *= 0.99
        
        # 移除死亡粒子
        self.particles = [p for p in self.particles if p.life > 0]
    
    def draw(self, surface: pygame.Surface, 
             to_screen: callable) -> None:
        """绘制粒子"""
        for p in self.particles:
            alpha = int(255 * p.life)
            color = (*p.color, alpha)
            pos = to_screen(p.x, p.y)
            size = max(1, int(p.size))
            
            particle_surf = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
            pygame.draw.circle(particle_surf, color, (size, size), size)
            surface.blit(particle_surf, (pos[0] - size, pos[1] - size))
    
    def emit(self, x: float, y: float, count: int = 10,
             color: Tuple[int, int, int] = (255, 200, 100),
             speed: float = 50, size: float = 5) -> None:
        """发射粒子"""
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            vel = random.uniform(0.3, 1.0) * speed
            vx = math.cos(angle) * vel
            vy = math.sin(angle) * vel
            life = random.uniform(0.5, 1.0)
            
            self.particles.append(Particle(
                x=x, y=y, vx=vx, vy=vy, life=life,
                color=color, size=random.uniform(size * 0.5, size),
                decay=random.uniform(0.5, 1.5)
            ))
    
    def emit_success(self, x: float, y: float) -> None:
        """成功特效（赛博朋克：电蓝+紫+白）"""
        colors = [(0, 207, 255), (155, 89, 255), (200, 240, 255)]
        for color in colors:
            self.emit(x, y, count=30, color=color, speed=110, size=10)
    
    def emit_fail(self, x: float, y: float) -> None:
        """失败特效"""
        colors = [(255, 100, 100), (255, 150, 100), (200, 80, 80)]
        for color in colors:
            self.emit(x, y, count=15, color=color, speed=80, size=6)
    
    def emit_collision(self, x: float, y: float) -> None:
        """碰撞特效"""
        self.emit(x, y, count=5, color=(200, 200, 200), speed=30, size=3)
    
    def emit_push(self, x: float, y: float) -> None:
        """推动特效（金黄 sparkle）"""
        self.emit(x, y, count=5, color=(255, 200, 50), speed=40, size=3)
    
    def emit_thrust(self, x: float, y: float, angle: float) -> None:
        """推进特效（赛博蓝焰）"""
        for _ in range(3):
            offset = random.uniform(-0.35, 0.35)
            vx = -math.cos(angle + offset) * 35
            vy = -math.sin(angle + offset) * 35
            life = random.uniform(0.2, 0.55)
            color = random.choice([(0, 180, 255), (100, 220, 255), (180, 240, 255)])

            self.particles.append(Particle(
                x=x, y=y, vx=vx, vy=vy, life=life,
                color=color, size=random.uniform(2, 4), decay=2.0
            ))
    
    def clear(self) -> None:
        """清除所有粒子"""
        self.particles.clear()
