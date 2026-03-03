"""环境测试"""
import unittest

import numpy as np

from spacecar.config import LunarTrackConfig
from spacecar.env import LunarTrackEnv


class TestLunarTrackEnv(unittest.TestCase):
    """测试游戏环境"""
    
    def setUp(self):
        """测试前准备"""
        self.cfg = LunarTrackConfig(seed=42)
        self.env = LunarTrackEnv(self.cfg)
    
    def test_reset(self):
        """测试重置"""
        obs, info = self.env.reset()
        self.assertEqual(obs.shape, (7,))
        self.assertEqual(self.env.steps, 0)
        self.assertEqual(info["reason"], "running")
    
    def test_obs_bounds(self):
        """测试观测值范围"""
        obs, _ = self.env.reset()
        self.assertTrue(np.all(obs >= -1))
        self.assertTrue(np.all(obs <= 1))
    
    def test_step(self):
        """测试执行动作"""
        obs, _ = self.env.reset()
        next_obs, reward, terminated, truncated, info = self.env.step(0)
        
        self.assertEqual(next_obs.shape, (7,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertEqual(self.env.steps, 1)
    
    def test_invalid_action(self):
        """测试无效动作"""
        self.env.reset()
        with self.assertRaises((IndexError, ValueError)):
            self.env.step(99)  # 无效动作
    
    def test_collision_detection(self):
        """测试碰撞检测"""
        self.env.reset()
        # 强制移动到边界外
        collision = self.env._move_rover(-10, -10)
        self.assertTrue(collision)
    
    def test_distance_calculation(self):
        """测试距离计算"""
        dist = self.env._dist(0, 0, 3, 4)
        self.assertAlmostEqual(dist, 5.0)
    
    def test_box_in_crater(self):
        """测试箱子掉坑检测"""
        self.env.reset()
        self.assertFalse(self.env._box_in_crater())
        
        # 强制将箱子放入陨石坑
        if self.env.craters:
            crater = self.env.craters[0]
            self.env.box.x = crater.x
            self.env.box.y = crater.y
            self.assertTrue(self.env._box_in_crater())
    
    def test_episode_termination(self):
        """测试回合终止"""
        obs, _ = self.env.reset()
        
        for _ in range(self.cfg.max_steps + 10):
            obs, reward, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                break
        
        self.assertTrue(terminated or truncated)


class TestPhysics(unittest.TestCase):
    """测试物理模拟"""
    
    def test_velocity_clamping(self):
        """测试速度限制"""
        cfg = LunarTrackConfig()
        env = LunarTrackEnv(cfg)
        env.reset()
        
        # 给车一个很大的速度
        env.rover.v = 100
        # 执行动作触发速度限制
        env.step(4)  # 前进动作
        # 速度应该被限制
        self.assertLessEqual(abs(env.rover.v), cfg.rover_max_speed)
    
    def test_friction_effect(self):
        """测试摩擦力效果"""
        cfg = LunarTrackConfig()
        env = LunarTrackEnv(cfg)
        env.reset()
        
        normal_terrain = cfg.terrains[0]
        hard_terrain = cfg.terrains[1]
        
        self.assertLess(hard_terrain.friction, normal_terrain.friction)


if __name__ == "__main__":
    unittest.main()
