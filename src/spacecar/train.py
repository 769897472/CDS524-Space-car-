"""简化版训练脚本"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .agent import QLearningAgent, QLearningConfig
from .config import LunarTrackConfig
from .env import LunarTrackEnv


def _init_snapshot_tools(snapshot_dir: str) -> tuple[Any, Any, Any, Path] | None:
    """初始化训练截图工具。"""
    try:
        import pygame
    except ImportError:
        print("警告: 未安装 pygame，跳过训练截图导出。")
        return None

    pygame.init()
    surface = pygame.Surface((1024, 768))
    font = pygame.font.SysFont("arial", 18)
    output_dir = Path(snapshot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return pygame, surface, font, output_dir


def _maybe_save_snapshot(
    snapshot_tools: tuple[Any, Any, Any, Path] | None,
    env: LunarTrackEnv,
    episode: int,
    reward: float,
    reason: str,
) -> None:
    """保存一次训练快照。"""
    if snapshot_tools is None:
        return
    pygame, surface, font, output_dir = snapshot_tools
    env.render(surface, font)
    name = f"episode_{episode:04d}_reward_{reward:+07.1f}_{reason}.png".replace(" ", "_")
    out_path = output_dir / name
    pygame.image.save(surface, str(out_path))


def train(
    episodes: int = 3000,
    seed: int = 42,
    save_path: str = "results/model.pkl",
    snapshot_dir: str | None = None,
    snapshot_every: int = 100,
    snapshot_max: int = 12,
) -> None:
    """训练智能体
    
    Args:
        episodes: 训练回合数
        seed: 随机种子
        save_path: 模型保存路径
    """
    # 创建环境
    cfg = LunarTrackConfig(seed=seed)
    env = LunarTrackEnv(cfg)
    
    # 创建智能体
    agent_cfg = QLearningConfig()
    agent = QLearningAgent(env.obs_dim, env.n_actions, agent_cfg)
    
    # 训练统计
    returns = []
    successes = []
    best_success_rate = 0.0
    
    snapshot_tools = _init_snapshot_tools(snapshot_dir) if snapshot_dir else None
    snapshot_count = 0

    print(f"开始训练 {episodes} 回合...")
    
    for episode in tqdm(range(episodes)):
        obs, _ = env.reset()
        done = False
        episode_return = 0.0
        
        while not done:
            # 选择动作
            action = agent.select_action(obs, training=True)
            
            # 执行动作
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 学习
            agent.learn(obs, action, reward, next_obs, done)
            
            obs = next_obs
            episode_return += reward
        
        returns.append(episode_return)
        reason = str(info.get("reason", "unknown"))
        successes.append(1 if reason == "success" else 0)

        should_snapshot = (
            snapshot_tools is not None
            and snapshot_count < snapshot_max
            and (
                (episode + 1) == 1
                or (episode + 1) % max(1, snapshot_every) == 0
                or (episode + 1) == episodes
            )
        )
        if should_snapshot:
            _maybe_save_snapshot(
                snapshot_tools,
                env,
                episode=episode + 1,
                reward=episode_return,
                reason=reason,
            )
            snapshot_count += 1
        
        # 每100回合评估一次
        if (episode + 1) % 100 == 0:
            recent_success_rate = np.mean(successes[-100:])
            recent_return = np.mean(returns[-100:])
            
            print(f"\n回合 {episode + 1}: 近100局成功率={recent_success_rate:.1%}, "
                  f"平均奖励={recent_return:.1f}, 探索率={agent.epsilon:.3f}")
            
            # 保存最佳模型
            if recent_success_rate > best_success_rate:
                best_success_rate = recent_success_rate
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                agent.save(save_path)
                print(f"  -> 保存最佳模型 (成功率 {best_success_rate:.1%})")
    
    # 保存最终模型
    agent.save(save_path)
    print(f"\n训练完成! 模型已保存到: {save_path}")
    print(f"最终成功率: {np.mean(successes[-100:]):.1%}")
    if snapshot_tools is not None:
        print(f"训练截图导出完成，共 {snapshot_count} 张。")
        pygame = snapshot_tools[0]
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="训练月球车AI")
    parser.add_argument("--episodes", type=int, default=1000, help="训练回合数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save", type=str, default="results/model.pkl", help="保存路径")
    parser.add_argument("--snapshot-dir", type=str, default=None,
                        help="训练截图输出目录（例如 docs/screenshots）")
    parser.add_argument("--snapshot-every", type=int, default=100,
                        help="每隔多少回合导出一次截图")
    parser.add_argument("--snapshot-max", type=int, default=12,
                        help="最多导出多少张截图")
    args = parser.parse_args()
    
    train(
        episodes=args.episodes,
        seed=args.seed,
        save_path=args.save,
        snapshot_dir=args.snapshot_dir,
        snapshot_every=args.snapshot_every,
        snapshot_max=args.snapshot_max,
    )


if __name__ == "__main__":
    main()
