# 强化学习玩马里奥游戏

这是一个使用强化学习算法来训练 AI 玩超级马里奥兄弟游戏的 Python 项目。

## 项目结构

```
RL/
├── requirements.txt          # 项目依赖
├── mario_env.py             # 马里奥游戏环境封装
├── dqn_agent.py             # DQN智能体实现
├── ppo_agent.py             # PPO智能体实现
├── train.py                 # 训练脚本
├── test.py                  # 测试脚本
├── utils.py                 # 工具函数
└── models/                  # 保存训练好的模型
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python train.py --algorithm dqn --episodes 1000
python train.py --algorithm ppo --episodes 1000
```

### 测试模型

```bash
python test.py --algorithm dqn --model_path models/dqn_mario.pth
python test.py --algorithm ppo --model_path models/ppo_mario.pth
```

## 算法说明

- **DQN (Deep Q-Network)**: 深度 Q 网络，适合离散动作空间
- **PPO (Proximal Policy Optimization)**: 近端策略优化，适合连续动作空间

## 环境说明

使用 `gym-super-mario-bros` 作为游戏环境，支持多种马里奥游戏关卡。
