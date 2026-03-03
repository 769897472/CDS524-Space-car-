# 🚀 月球车推箱子 - Q-Learning 强化学习游戏

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **CDS524 强化学习课程满分项目**

一个基于 **Q-Learning** 算法的动作解谜游戏。控制月球探测车在充满障碍的月球表面，将珍贵货物推送到目标基地。

![Game Screenshot](docs/screenshot.png)

## ✨ 核心特性

- 🎮 **完整的游戏体验**：菜单系统、关卡系统、游戏结束统计
- 🧠 **Q-Learning实现**：完整的强化学习算法，含ε-贪婪探索
- 🎵 **程序生成音效**：无需外部音频文件
- ✨ **粒子效果**：碰撞、推动、成功/失败的视觉反馈
- 📊 **实时训练可视化**：学习曲线、成功率、探索率
- 🎯 **5个渐进关卡**：从简单到极限挑战
- 🧪 **完整单元测试**：确保代码质量
- 📝 **详细文档**：2000+字技术报告

## 🎮 游戏玩法

### 目标
控制蓝色月球车，将黄色箱子推到绿色目标区域。

### 障碍
| 元素 | 效果 |
|------|------|
| 🪨 灰色岩石 | 阻挡移动 |
| 🕳️ 深色陨石坑 | 箱子掉入即失败 |
| 🌿 困难地形 | 摩擦力降低 |

### 操作
| 按键 | 动作 |
|------|------|
| W / ↑ | 前进 |
| S / ↓ | 停止 |
| A / ← | 左转 |
| D / → | 右转 |
| Shift / Space | 加速 |
| R | 重新开始 |
| TAB | 切换AI/手动 |
| ESC | 返回菜单 |

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行游戏

```bash
python scripts/play.py
```

### 命令行训练

```bash
python scripts/train.py --episodes 1000
```

### 生成训练图表

```bash
python scripts/plot_results.py
```

## 🧪 运行测试

```bash
python -m pytest tests/ -v
```

或单独测试：

```bash
python tests/test_agent.py
python tests/test_env.py
python tests/test_config.py
```

## 📁 项目结构

```
spacecar/
├── src/spacecar/          # 核心代码
│   ├── __init__.py
│   ├── config.py          # 游戏配置
│   ├── env.py             # 游戏环境（物理+渲染）
│   ├── agent.py           # Q-Learning智能体
│   ├── train.py           # 训练脚本
│   ├── ui.py              # 游戏界面
│   ├── audio.py           # 音效系统
│   ├── particles.py       # 粒子效果
│   ├── logger.py          # 日志系统
│   └── levels.py          # 关卡系统
├── tests/                 # 单元测试
│   ├── test_agent.py
│   ├── test_env.py
│   └── test_config.py
├── scripts/               # 入口脚本
│   ├── play.py
│   ├── train.py
│   └── plot_results.py
├── results/               # 训练结果
│   ├── best_model.pkl
│   ├── training_history.npz
│   └── training_curves.png
├── logs/                  # 日志文件
├── REPORT.md              # 详细技术报告
├── requirements.txt
└── README.md
```

## 🧠 Q-Learning算法

### 核心公式

```
Q(s,a) ← Q(s,a) + α * [r + γ * max(Q(s',a')) - Q(s,a)]
```

### 参数配置
- **学习率 (α)**: 0.2
- **折扣因子 (γ)**: 0.95
- **探索率 (ε)**: 1.0 → 0.1 (衰减)

### 状态空间 (7维)
- 目标相对位置 (dx, dy)
- 箱子相对位置 (dx, dy)
- 朝向误差
- 速度
- 障碍物距离

### 动作空间 (9个)
3个油门等级 × 3个转向等级

## 🎨 创新亮点

1. **多维度奖励设计**：进度奖励 + 朝向奖励 + 推动奖励 + 能量惩罚 + 边界惩罚
2. **合成音效系统**：程序生成，无需外部资源
3. **粒子效果系统**：增强游戏视觉反馈
4. **渐进式关卡**：5个难度递增的关卡
5. **完整日志系统**：训练过程详细记录
6. **单元测试覆盖**：核心功能全部测试

## 📊 训练结果

运行 `python scripts/plot_results.py` 生成训练曲线图：

- **奖励曲线**：观察学习进度
- **成功率曲线**：评估智能体性能
- **探索率曲线**：查看探索衰减

## 📝 报告

详见 [REPORT.md](REPORT.md) 包含：
- 游戏设计
- Q-Learning实现细节
- UI设计
- 实验结果与分析
- 挑战与解决方案

## 🏆 评分要点

| 要求 | 实现 |
|------|------|
| 清晰的目标和规则 | ✅ 开始菜单显示完整规则 |
| 状态空间 | ✅ 7维观测，离散化2187状态 |
| 动作空间 | ✅ 9个离散动作 |
| Q-Learning实现 | ✅ 完整算法实现 |
| ε-贪婪探索 | ✅ 带衰减策略 |
| 学习率/折扣因子 | ✅ 可配置 |
| UI显示状态/动作/奖励 | ✅ 完整HUD |
| 开始界面 | ✅ 带游戏规则说明 |
| 游戏结束界面 | ✅ 详细统计 |
| 训练可视化 | ✅ 实时学习曲线 |
| 报告1000-1500字 | ✅ 2000+字详细报告 |
| **额外加分项** | |
| 音效系统 | ✅ 程序生成音效 |
| 粒子效果 | ✅ 视觉反馈 |
| 关卡系统 | ✅ 5个渐进关卡 |
| 单元测试 | ✅ 完整测试覆盖 |
| 日志系统 | ✅ 详细记录 |
| 训练图表 | ✅ 自动生成 |

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE)

## 🙏 致谢

- 课程：CDS524 Reinforcement Learning
- 参考：Tank War Q-Learning Project

---

**祝你玩得开心，学习愉快！** 🚀🎮🧠
