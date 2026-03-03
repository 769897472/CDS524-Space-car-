"""日志系统"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


class GameLogger:
    """游戏日志记录器"""
    
    def __init__(self, log_dir: str = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # 创建格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 文件处理器
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            self.log_dir / f"game_{timestamp}.log"
        )
        file_handler.setFormatter(formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        
        # 创建日志器
        self.logger = logging.getLogger("SpaceCar")
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # 游戏统计
        self.stats: Dict[str, Any] = {
            "episodes": [],
            "rewards": [],
            "successes": [],
            "start_time": datetime.now().isoformat()
        }
    
    def info(self, msg: str) -> None:
        """记录信息"""
        self.logger.info(msg)
    
    def debug(self, msg: str) -> None:
        """记录调试信息"""
        self.logger.debug(msg)
    
    def warning(self, msg: str) -> None:
        """记录警告"""
        self.logger.warning(msg)
    
    def error(self, msg: str) -> None:
        """记录错误"""
        self.logger.error(msg)
    
    def log_episode(self, episode: int, reward: float, 
                   success: bool, info: Dict) -> None:
        """记录回合数据"""
        self.stats["episodes"].append(episode)
        self.stats["rewards"].append(reward)
        self.stats["successes"].append(success)
        
        self.logger.info(
            f"Episode {episode}: reward={reward:+.2f}, "
            f"success={success}, steps={info.get('steps', 0)}"
        )
    
    def log_training_progress(self, episode: int, epsilon: float,
                             q_table_size: int) -> None:
        """记录训练进度"""
        self.logger.info(
            f"Training progress: episode={episode}, "
            f"epsilon={epsilon:.3f}, q_table_size={q_table_size}"
        )
    
    def save_stats(self) -> None:
        """保存统计数据"""
        self.stats["end_time"] = datetime.now().isoformat()
        
        stats_path = self.log_dir / "training_stats.json"
        with open(stats_path, "w") as f:
            json.dump(self.stats, f, indent=2)
        
        self.logger.info(f"Statistics saved to {stats_path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.stats["episodes"]:
            return {}
        
        rewards = self.stats["rewards"]
        successes = self.stats["successes"]
        
        return {
            "total_episodes": len(self.stats["episodes"]),
            "total_successes": sum(successes),
            "success_rate": sum(successes) / len(successes),
            "avg_reward": sum(rewards) / len(rewards),
            "max_reward": max(rewards),
            "min_reward": min(rewards),
            "start_time": self.stats["start_time"],
        }
