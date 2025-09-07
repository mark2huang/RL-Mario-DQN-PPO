#!/usr/bin/env python3
"""
强化学习马里奥游戏快速开始脚本
帮助用户快速体验项目功能
"""

import os
import sys
import time
import subprocess


def check_dependencies():
    """检查依赖是否安装"""
    print("🔍 检查依赖...")

    required_packages = [
        'torch', 'gym', 'gym_super_mario_bros', 'cv2', 'numpy', 'matplotlib'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - 未安装")
            missing_packages.append(package)

    if missing_packages:
        print(f"\n❌ 缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False

    print("✅ 所有依赖已安装")
    return True


def create_directories():
    """创建必要的目录"""
    print("\n📁 创建目录...")

    directories = ['models', 'experiments', 'results']

    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"  创建目录: {directory}")
        else:
            print(f"  目录已存在: {directory}")

    print("✅ 目录创建完成")


def test_environment():
    """测试游戏环境"""
    print("\n🎮 测试游戏环境...")

    try:
        # 测试环境导入
        from mario_env import create_mario_env

        # 创建环境
        env = create_mario_env(world=1, stage=1)

        print(f"  环境: {env}")
        print(f"  观察空间: {env.observation_space}")
        print(f"  动作空间: {env.action_space}")

        # 测试环境重置
        obs = env.reset()
        print(f"  观察形状: {obs.shape}")

        # 测试随机动作
        action = env.env.get_random_action()
        obs, reward, done, info = env.step(action)
        print(f"  动作测试: 动作={action}, 奖励={reward:.2f}")

        env.close()
        print("✅ 环境测试成功")
        return True

    except Exception as e:
        print(f"❌ 环境测试失败: {e}")
        return False


def test_agents():
    """测试智能体"""
    print("\n🤖 测试智能体...")

    try:
        # 测试DQN智能体
        from dqn_agent import DQNAgent
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  使用设备: {device}")

        # 创建智能体
        agent = DQNAgent((4, 84, 84), 7, device)
        print("  ✓ DQN智能体创建成功")

        # 测试PPO智能体
        from ppo_agent import PPOAgent
        ppo_agent = PPOAgent((4, 84, 84), 7, device)
        print("  ✓ PPO智能体创建成功")

        print("✅ 智能体测试成功")
        return True

    except Exception as e:
        print(f"❌ 智能体测试失败: {e}")
        return False


def run_mini_training():
    """运行迷你训练"""
    print("\n🎯 运行迷你训练...")

    try:
        from mario_env import create_mario_env
        from dqn_agent import DQNAgent
        import torch

        # 创建环境
        env = create_mario_env(world=1, stage=1)

        # 创建智能体
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        agent = DQNAgent(env.observation_space.shape,
                         env.action_space.n, device)

        print("  开始迷你训练 (5个回合)...")

        # 训练几个回合
        episode_rewards = []

        for episode in range(5):
            state = env.reset()
            total_reward = 0
            steps = 0

            done = False
            while not done and steps < 500:  # 限制步数
                action = agent.select_action(state, training=True)
                next_state, reward, done, info = env.step(action)

                agent.store_experience(state, action, reward, next_state, done)
                loss = agent.train()

                state = next_state
                total_reward += reward
                steps += 1

            episode_rewards.append(total_reward)
            print(f"    回合 {episode + 1}: 奖励={total_reward:.2f}, 步数={steps}")

        env.close()

        avg_reward = sum(episode_rewards) / len(episode_rewards)
        print(f"  平均奖励: {avg_reward:.2f}")

        print("✅ 迷你训练完成")
        return True

    except Exception as e:
        print(f"❌ 迷你训练失败: {e}")
        return False


def show_next_steps():
    """显示下一步操作"""
    print("\n" + "=" * 60)
    print("🎉 快速开始完成!")
    print("=" * 60)
    print("现在你可以:")
    print("\n1. 🚀 运行完整演示")
    print("   python demo.py")

    print("\n2. 🎯 开始训练")
    print("   python train.py --algorithm dqn --episodes 1000")
    print("   python train.py --algorithm ppo --episodes 1000")

    print("\n3. 🧪 测试模型")
    print("   python test.py --algorithm dqn --model_path models/dqn_mario.pth")

    print("\n4. 🎮 使用交互式菜单")
    print("   python start.py")

    print("\n5. 📚 查看帮助")
    print("   python train.py --help")
    print("   python test.py --help")

    print("\n💡 建议:")
    print("  • 首次使用建议运行演示脚本")
    print("  • 训练时建议关闭渲染以提高速度")
    print("  • 可以尝试不同的游戏关卡")
    print("  • 调整超参数以获得更好的性能")

    print("\n📖 更多信息请查看:")
    print("  • README.md - 项目说明")
    print("  • INSTALL.md - 安装指南")
    print("  • 代码注释 - 详细实现说明")


def main():
    """主函数"""
    print("🎮 强化学习马里奥游戏 - 快速开始")
    print("=" * 60)
    print("这个脚本将帮助你快速设置和测试项目")
    print("=" * 60)

    try:
        # 1. 检查依赖
        if not check_dependencies():
            print("\n❌ 依赖检查失败，请先安装依赖")
            return

        # 2. 创建目录
        create_directories()

        # 3. 测试环境
        if not test_environment():
            print("\n❌ 环境测试失败")
            return

        # 4. 测试智能体
        if not test_agents():
            print("\n❌ 智能体测试失败")
            return

        # 5. 运行迷你训练
        if not run_mini_training():
            print("\n❌ 迷你训练失败")
            return

        # 6. 显示下一步操作
        show_next_steps()

    except KeyboardInterrupt:
        print("\n\n❌ 快速开始被用户中断")
    except Exception as e:
        print(f"\n❌ 快速开始过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
