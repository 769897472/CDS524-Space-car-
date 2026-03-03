"""配置测试"""
import unittest

from spacecar.config import LunarTrackConfig, TerrainSpec


class TestTerrainSpec(unittest.TestCase):
    """测试地形规格"""
    
    def test_terrain_creation(self):
        terrain = TerrainSpec(
            name="test",
            friction=0.8,
            drag=0.1,
            color=(100, 100, 100)
        )
        self.assertEqual(terrain.name, "test")
        self.assertEqual(terrain.friction, 0.8)


class TestLunarTrackConfig(unittest.TestCase):
    """测试游戏配置"""
    
    def test_default_config(self):
        cfg = LunarTrackConfig()
        self.assertEqual(cfg.obs_dim, 7)
        self.assertEqual(cfg.action_dim, 9)
        self.assertEqual(len(cfg.action_map), 9)
        self.assertEqual(len(cfg.action_labels), 9)
    
    def test_action_map_shape(self):
        cfg = LunarTrackConfig()
        for action in cfg.action_map:
            self.assertEqual(len(action), 2)  # (throttle, turn)
            self.assertTrue(0 <= action[0] <= 1)  # throttle in [0, 1]
            self.assertTrue(-1 <= action[1] <= 1)  # turn in [-1, 1]
    
    def test_terrains(self):
        cfg = LunarTrackConfig()
        self.assertIn(0, cfg.terrains)
        self.assertIn(1, cfg.terrains)
        self.assertEqual(cfg.terrains[0].name, "normal")
        self.assertEqual(cfg.terrains[1].name, "hard")


if __name__ == "__main__":
    unittest.main()
