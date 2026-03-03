"""简化版配置 - 月球车推箱子任务"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TerrainSpec:
    """地形规格"""
    name: str
    friction: float  # 摩擦力
    drag: float      # 阻力
    color: Tuple[int, int, int]  # 显示颜色


@dataclass
class LunarTrackConfig:
    """游戏配置"""
    # 时间设置
    dt: float = 0.05           # 每步时间(秒)
    max_steps: int = 600       # 最大步数
    
    # 世界大小
    world_w: float = 20.0      # 世界宽度
    world_h: float = 12.0      # 世界高度
    
    # 月球车参数
    rover_radius: float = 0.4
    rover_max_speed: float = 3.0
    rover_max_accel: float = 4.0
    rover_turn_rate: float = 2.0
    
    # 箱子参数
    box_radius: float = 0.45
    box_goal_radius: float = 1.0
    
    # 障碍物参数（只保留静态岩石和陨石坑）
    rock_radius_min: float = 0.25
    rock_radius_max: float = 0.55
    rock_count: int = 5
    
    crater_radius_min: float = 0.5
    crater_radius_max: float = 1.0
    crater_count: int = 2
    
    # 地形参数
    soft_ratio: float = 0.0  # 困难地形比例
    
    # 奖励设置
    reward_box_progress: float = 10.0   # 箱子向目标移动的奖励
    reward_rover_box_progress: float = 1.0  # 车向箱子移动的奖励
    penalty_collision: float = 5.0      # 碰撞惩罚
    penalty_energy: float = 0.05        # 能量消耗惩罚
    success_bonus: float = 100.0        # 成功奖励
    fail_penalty: float = -50.0         # 失败惩罚
    
    seed: int | None = None
    
    # 两种地形：普通和困难
    terrains: Dict[int, TerrainSpec] = field(
        default_factory=lambda: {
            0: TerrainSpec(
                name="normal",
                friction=0.9,
                drag=0.1,
                color=(100, 120, 140),
            ),
            1: TerrainSpec(
                name="hard",
                friction=0.5,
                drag=0.3,
                color=(80, 90, 70),
            ),
        }
    )

    @property
    def action_map(self) -> List[Tuple[float, float]]:
        """动作: (油门, 转向)"""
        # 6个动作：停止/前进/加速 × 左转/直行/右转
        throttles = [0.0, 0.6, 1.0]
        turns = [-1.0, 0.0, 1.0]
        return [(t, tr) for t in throttles for tr in turns]

    @property
    def action_labels(self) -> List[str]:
        return [
            "Stop-Left", "Stop", "Stop-Right",
            "Cruise-Left", "Cruise", "Cruise-Right",
            "Boost-Left", "Boost", "Boost-Right",
        ]

    @property
    def action_dim(self) -> int:
        return len(self.action_map)

    @property
    def obs_dim(self) -> int:
        # 简化观测: [目标相对x, 目标相对y, 箱子相对x, 箱子相对y, 
        #           朝向误差, 速度, 到障碍物的距离]
        return 7
