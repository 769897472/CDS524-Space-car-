"""简化版 Q-Learning 智能体"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class QLearningConfig:
    """Q-Learning配置"""
    alpha: float = 0.2         # 学习率
    gamma: float = 0.95        # 折扣因子
    epsilon_start: float = 1.0 # 初始探索率
    epsilon_end: float = 0.1   # 最终探索率
    epsilon_decay: float = 0.995 # 探索衰减


class QLearningAgent:
    """Q-Learning智能体 - 使用离散化状态"""
    
    def __init__(self, obs_dim: int, action_dim: int, 
                 cfg: QLearningConfig | None = None) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg or QLearningConfig()
        self.q_table: Dict[Tuple[int, ...], np.ndarray] = {}
        self.epsilon = self.cfg.epsilon_start
        self.steps = 0
        
        # 状态分桶 (每维分成3个区间)
        self.n_bins = 3

    def _discretize(self, obs: np.ndarray) -> Tuple[int, ...]:
        """将连续观测转换为离散状态"""
        # 将[-1,1]映射到[0, n_bins-1]
        bins = np.clip(((obs + 1) / 2 * self.n_bins).astype(int), 
                      0, self.n_bins - 1)
        return tuple(bins)

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """选择动作"""
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"观测维度错误: 期望 {(self.obs_dim,)}, 得到 {obs.shape}")
        state = self._discretize(obs)
        
        # epsilon-贪婪
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        # 获取Q值
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_dim)
        
        return int(np.argmax(self.q_table[state]))

    def learn(self, obs: np.ndarray, action: int, 
              reward: float, next_obs: np.ndarray, done: bool) -> None:
        """学习更新"""
        self.steps += 1
        
        state = self._discretize(obs)
        next_state = self._discretize(next_obs)
        
        # 初始化Q值
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_dim)
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(self.action_dim)
        
        # Q值更新
        current_q = self.q_table[state][action]
        next_max_q = np.max(self.q_table[next_state]) if not done else 0
        new_q = current_q + self.cfg.alpha * (reward + self.cfg.gamma * next_max_q - current_q)
        self.q_table[state][action] = new_q
        
        # 衰减探索率
        self.epsilon = max(self.cfg.epsilon_end, 
                          self.epsilon * self.cfg.epsilon_decay)

    def save(self, path: str) -> None:
        """保存模型"""
        with open(path, "wb") as f:
            pickle.dump({
                "q_table": self.q_table,
                "epsilon": self.epsilon,
                "steps": self.steps,
            }, f)

    def load(self, path: str) -> None:
        """加载模型"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        # 验证数据完整性
        if "q_table" not in data:
            raise ValueError("模型文件损坏: 缺少 q_table")
        if "epsilon" not in data:
            raise ValueError("模型文件损坏: 缺少 epsilon")
        
        self.q_table = data["q_table"]
        self.epsilon = float(data.get("epsilon", 0.1))
        self.steps = int(data.get("steps", 0))
