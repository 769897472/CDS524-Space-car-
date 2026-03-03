"""关卡系统"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class LevelConfig:
    """关卡配置"""
    name: str
    description: str
    rock_count: int
    crater_count: int
    soft_ratio: float
    time_limit: int
    min_success_rate: float  # 解锁下一关所需成功率


class LevelManager:
    """关卡管理器"""
    
    def __init__(self) -> None:
        self.current_level = 0
        self.levels = [
            LevelConfig(
                name="Tutorial Grounds",
                description="Learn the controls with no obstacles",
                rock_count=0,
                crater_count=0,
                soft_ratio=0.0,
                time_limit=800,
                min_success_rate=0.3
            ),
            LevelConfig(
                name="Rock Field",
                description="Watch out for static rocks",
                rock_count=3,
                crater_count=0,
                soft_ratio=0.0,
                time_limit=700,
                min_success_rate=0.4
            ),
            LevelConfig(
                name="Crater Zone",
                description="Keep the box away from craters",
                rock_count=2,
                crater_count=2,
                soft_ratio=0.0,
                time_limit=650,
                min_success_rate=0.5
            ),
            LevelConfig(
                name="Rough Terrain",
                description="Low-traction terrain makes control harder",
                rock_count=3,
                crater_count=2,
                soft_ratio=0.3,
                time_limit=600,
                min_success_rate=0.5
            ),
            LevelConfig(
                name="Extreme Challenge",
                description="Highest difficulty mission",
                rock_count=5,
                crater_count=3,
                soft_ratio=0.4,
                time_limit=500,
                min_success_rate=0.6
            ),
        ]
        self.level_stats: Dict[int, Dict] = {
            i: {"attempts": 0, "successes": 0, "best_time": float('inf')}
            for i in range(len(self.levels))
        }
    
    def get_current_level(self) -> LevelConfig:
        """获取当前关卡"""
        return self.levels[self.current_level]
    
    def get_level(self, index: int) -> Optional[LevelConfig]:
        """获取指定关卡"""
        if 0 <= index < len(self.levels):
            return self.levels[index]
        return None
    
    def next_level(self) -> bool:
        """进入下一关"""
        if self.current_level < len(self.levels) - 1:
            # 检查是否解锁
            stats = self.level_stats[self.current_level]
            success_rate = stats["successes"] / max(1, stats["attempts"])
            min_rate = self.levels[self.current_level].min_success_rate
            
            if success_rate >= min_rate:
                self.current_level += 1
                return True
        return False
    
    def previous_level(self) -> bool:
        """返回上一关"""
        if self.current_level > 0:
            self.current_level -= 1
            return True
        return False
    
    def set_level(self, index: int) -> bool:
        """设置当前关卡"""
        if 0 <= index < len(self.levels):
            self.current_level = index
            return True
        return False
    
    def record_attempt(self, success: bool, time: float) -> None:
        """记录尝试结果"""
        stats = self.level_stats[self.current_level]
        stats["attempts"] += 1
        if success:
            stats["successes"] += 1
            stats["best_time"] = min(stats["best_time"], time)
    
    def is_unlocked(self, level_index: int) -> bool:
        """检查关卡是否解锁"""
        if level_index <= self.current_level:
            return True
        
        # 前一关成功率达标则解锁
        if level_index > 0:
            prev_stats = self.level_stats[level_index - 1]
            prev_rate = prev_stats["successes"] / max(1, prev_stats["attempts"])
            return prev_rate >= self.levels[level_index - 1].min_success_rate
        
        return False
    
    def get_progress(self) -> Dict:
        """获取进度信息"""
        total_levels = len(self.levels)
        completed = sum(1 for i in range(total_levels) 
                       if self.level_stats[i]["successes"] > 0)
        
        return {
            "current": self.current_level + 1,
            "total": total_levels,
            "completed": completed,
            "percent": completed / total_levels * 100
        }
    
    def get_all_level_status(self) -> List[Dict]:
        """获取所有关卡状态"""
        result = []
        for i, level in enumerate(self.levels):
            stats = self.level_stats[i]
            success_rate = stats["successes"] / max(1, stats["attempts"])
            result.append({
                "index": i,
                "name": level.name,
                "description": level.description,
                "unlocked": self.is_unlocked(i),
                "attempts": stats["attempts"],
                "successes": stats["successes"],
                "success_rate": success_rate,
                "best_time": stats["best_time"] if stats["successes"] > 0 else None
            })
        return result
