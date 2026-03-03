#!/usr/bin/env python3
"""生成训练结果图表 - 增强版"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_training_results(history_path: str = "results/training_history.npz",
                         output_path: str = "results/training_curves.png"):
    """绘制训练曲线 - 包含6个子图"""
    
    if not Path(history_path).exists():
        print(f"错误: 找不到训练历史文件 {history_path}")
        print("请先运行训练!")
        sys.exit(1)
    
    data = np.load(history_path)
    episodes = data['episodes']
    rewards = data['rewards']
    successes = data['successes']
    epsilon = data['epsilon']
    
    # 计算移动平均
    window = 50
    if len(rewards) >= window:
        reward_ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
        success_ma = np.convolve(successes, np.ones(window)/window, mode='valid')
        ma_episodes = episodes[window-1:]
    else:
        reward_ma = rewards
        success_ma = successes
        ma_episodes = episodes
    
    # 计算累积成功率（最近100局）
    cumulative_success = []
    for i in range(len(successes)):
        start = max(0, i - 99)
        cumulative_success.append(np.mean(successes[start:i+1]))
    
    # 创建图表 (2行3列)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Q-Learning Training Analysis', fontsize=16, fontweight='bold')
    
    # 1. 奖励曲线 (原始+移动平均)
    ax1 = axes[0, 0]
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    if len(ma_episodes) > 0:
        ax1.plot(ma_episodes, reward_ma, color='blue', linewidth=2, label=f'MA({window})')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 成功率曲线
    ax2 = axes[0, 1]
    ax2.plot(episodes, successes, alpha=0.3, color='green', label='Success (0/1)')
    ax2.plot(episodes, cumulative_success, color='green', linewidth=2, label='Cumulative Success Rate')
    if len(ma_episodes) > 0:
        ax2.plot(ma_episodes, success_ma, color='darkgreen', linewidth=2, linestyle='--', 
                label=f'MA({window})')
    ax2.set_ylabel('Success')
    ax2.set_title('Success Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.1, 1.1)
    
    # 3. 探索率曲线
    ax3 = axes[0, 2]
    ax3.plot(episodes, epsilon, color='red', linewidth=2, label='Epsilon')
    ax3.set_ylabel('Epsilon')
    ax3.set_title('Exploration Rate Decay')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 奖励分布直方图
    ax4 = axes[1, 0]
    ax4.hist(rewards, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    ax4.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rewards):.1f}')
    ax4.set_xlabel('Reward')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Reward Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 学习阶段分析 (每100局的成功率)
    ax5 = axes[1, 1]
    phase_size = 100
    phases = []
    phase_success_rates = []
    for i in range(0, len(successes), phase_size):
        end = min(i + phase_size, len(successes))
        phase_success = np.mean(successes[i:end])
        phases.append(f"{i}-{end}")
        phase_success_rates.append(phase_success)
    
    colors = plt.cm.RdYlGn(np.array(phase_success_rates))
    bars = ax5.bar(range(len(phases)), phase_success_rates, color=colors, edgecolor='black')
    ax5.set_xticks(range(len(phases)))
    ax5.set_xticklabels(phases, rotation=45, ha='right')
    ax5.set_ylabel('Success Rate')
    ax5.set_title('Success Rate by Phase')
    ax5.set_ylim(0, 1)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 在每个柱子上添加数值标签
    for bar, rate in zip(bars, phase_success_rates):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{rate:.1%}', ha='center', va='bottom', fontsize=9)
    
    # 6. 统计摘要
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    summary_text = f"""
    Training Summary
    =================
    
    Total Episodes: {len(episodes)}
    
    Success Rate: {np.mean(successes):.1%}
    
    Reward Statistics:
      Mean: {np.mean(rewards):.2f}
      Std:  {np.std(rewards):.2f}
      Max:  {np.max(rewards):.2f}
      Min:  {np.min(rewards):.2f}
    
    Final Epsilon: {epsilon[-1]:.3f}
    
    Early Success (1-100): {np.mean(successes[:100]):.1%}
    Late Success (901-1000): {np.mean(successes[-100:]):.1%}
    """
    
    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
            fontsize=11, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存到: {output_path}")
    
    # 打印统计信息
    print("\n" + "="*50)
    print("训练统计:")
    print("="*50)
    print(f"  总回合数: {len(episodes)}")
    print(f"  总成功次数: {int(sum(successes))}")
    print(f"  总体成功率: {np.mean(successes):.1%}")
    print(f"\n  奖励统计:")
    print(f"    平均值: {np.mean(rewards):.2f}")
    print(f"    标准差: {np.std(rewards):.2f}")
    print(f"    最高值: {np.max(rewards):.2f}")
    print(f"    最低值: {np.min(rewards):.2f}")
    print(f"\n  阶段成功率:")
    for i, (phase, rate) in enumerate(zip(phases, phase_success_rates)):
        print(f"    回合 {phase}: {rate:.1%}")
    print(f"\n  最终探索率: {epsilon[-1]:.3f}")
    print("="*50)


if __name__ == "__main__":
    plot_training_results()
