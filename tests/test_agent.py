"""智能体测试"""
import unittest
import tempfile
import os

import numpy as np

from spacecar.agent import QLearningAgent, QLearningConfig


class TestQLearningConfig(unittest.TestCase):
    """测试Q-Learning配置"""
    
    def test_default_values(self):
        cfg = QLearningConfig()
        self.assertEqual(cfg.alpha, 0.2)
        self.assertEqual(cfg.gamma, 0.95)
        self.assertEqual(cfg.epsilon_start, 1.0)
        self.assertEqual(cfg.epsilon_end, 0.1)


class TestQLearningAgent(unittest.TestCase):
    """测试Q-Learning智能体"""
    
    def setUp(self):
        self.agent = QLearningAgent(obs_dim=7, action_dim=9)
    
    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.agent.obs_dim, 7)
        self.assertEqual(self.agent.action_dim, 9)
        self.assertEqual(self.agent.epsilon, 1.0)
        self.assertEqual(len(self.agent.q_table), 0)
    
    def test_discretize(self):
        """测试状态离散化"""
        obs = np.zeros(7)
        state = self.agent._discretize(obs)
        self.assertEqual(len(state), 7)
        self.assertTrue(all(0 <= s < 3 for s in state))
    
    def test_select_action_exploration(self):
        """测试探索阶段"""
        self.agent.epsilon = 1.0  # 强制探索
        obs = np.zeros(7)
        
        actions = [self.agent.select_action(obs, training=True) for _ in range(100)]
        # 应该随机选择所有动作
        self.assertTrue(len(set(actions)) > 1)
    
    def test_select_action_exploitation(self):
        """测试利用阶段"""
        self.agent.epsilon = 0.0  # 强制利用
        obs = np.zeros(7)
        
        # 先学习一些经验
        for i in range(10):
            self.agent.q_table[(1, 1, 1, 1, 1, 1, 1)] = np.array([i] * 9)
        
        action = self.agent.select_action(obs, training=True)
        self.assertIsInstance(action, (int, np.integer))
        self.assertTrue(0 <= action < 9)
    
    def test_learn(self):
        """测试学习过程"""
        obs = np.zeros(7)
        next_obs = np.ones(7) * 0.5
        
        # 学习前记录epsilon
        old_epsilon = self.agent.epsilon
        
        self.agent.learn(obs, 0, 1.0, next_obs, False)
        
        # epsilon应该衰减
        self.assertLess(self.agent.epsilon, old_epsilon)
        
        # Q表应该有数据
        self.assertGreater(len(self.agent.q_table), 0)
    
    def test_save_load(self):
        """测试模型保存和加载"""
        # 学习一些数据
        obs = np.zeros(7)
        for _ in range(10):
            self.agent.learn(obs, 0, 1.0, obs, False)
        
        # 保存
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
        
        try:
            self.agent.save(path)
            
            # 创建新agent并加载
            new_agent = QLearningAgent(obs_dim=7, action_dim=9)
            new_agent.load(path)
            
            self.assertEqual(len(new_agent.q_table), len(self.agent.q_table))
            self.assertEqual(new_agent.steps, self.agent.steps)
        finally:
            os.unlink(path)
    
    def test_load_invalid_file(self):
        """测试加载无效文件"""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"invalid data")
            path = f.name
        
        try:
            with self.assertRaises(Exception):
                self.agent.load(path)
        finally:
            os.unlink(path)
    
    def test_obs_validation(self):
        """测试观测值验证"""
        obs = np.zeros(5)  # 错误维度
        with self.assertRaises(ValueError):
            self.agent.select_action(obs)


if __name__ == "__main__":
    unittest.main()
