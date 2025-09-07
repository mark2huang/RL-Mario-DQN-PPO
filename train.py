#!/usr/bin/env python3
"""
强化学习训练脚本
支持DQN和PPO算法训练马里奥游戏
"""

import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from mario_env import create_mario_env
from dqn_agent import DQNAgent, DQNTrainer
from ppo_agent import PPOAgent, PPOTrainer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='强化学习训练马里奥游戏')

    parser.add_argument('--algorithm', type=str, default='dqn',
                        choices=['dqn', 'ppo'], help='训练算法')
    parser.add_argument('--episodes', type=int, default=1000,
                        help='训练回合数')
    parser.add_argument('--world', type=int, default=1,
                        help='游戏世界编号 (1-8)')
    parser.add_argument('--stage', type=int, default=1,
                        help='游戏关卡编号 (1-4)')
    parser.add_argument('--render', action='store_true',
                        help='是否渲染游戏画面')
    parser.add_argument('--save_every', type=int, default=100,
                        help='保存模型的频率')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型保存路径')
    parser.add_argument('--load_model', type=str, default=None,
                        help='加载已有模型路径')
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备 (cpu/cuda/auto)')

    return parser.parse_args()


def setup_device(device_arg):
    """设置计算设备"""
    if device_arg == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(
            f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    return device


def create_agent(algorithm, state_shape, n_actions, device):
    """创建智能体"""
    if algorithm == 'dqn':
        agent = DQNAgent(state_shape, n_actions, device)
        print("创建DQN智能体")
    elif algorithm == 'ppo':
        agent = PPOAgent(state_shape, n_actions, device)
        print("创建PPO智能体")
    else:
        raise ValueError(f"不支持的算法: {algorithm}")

    return agent


def create_trainer(algorithm, agent, env, device):
    """创建训练器"""
    if algorithm == 'dqn':
        trainer = DQNTrainer(agent, env, device)
        print("创建DQN训练器")
    elif algorithm == 'ppo':
        trainer = PPOTrainer(agent, env, device)
        print("创建PPO训练器")
    else:
        raise ValueError(f"不支持的算法: {algorithm}")

    return trainer


def plot_training_results(rewards, lengths, losses, algorithm, save_path=None):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{algorithm.upper()} 训练结果', fontsize=16)

    # 奖励曲线
    axes[0, 0].plot(rewards, alpha=0.6, color='blue')
    if len(rewards) > 10:
        # 移动平均
        window = min(10, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(rewards)), moving_avg,
                        color='red', linewidth=2, label=f'{window}回合移动平均')
        axes[0, 0].legend()

    axes[0, 0].set_title('回合奖励')
    axes[0, 0].set_xlabel('回合')
    axes[0, 0].set_ylabel('奖励')
    axes[0, 0].grid(True, alpha=0.3)

    # 回合长度
    axes[0, 1].plot(lengths, alpha=0.6, color='green')
    axes[0, 1].set_title('回合长度')
    axes[0, 1].set_xlabel('回合')
    axes[0, 1].set_ylabel('步数')
    axes[0, 1].grid(True, alpha=0.3)

    # 损失曲线
    if losses:
        axes[1, 0].plot(losses, alpha=0.6, color='orange')
        axes[1, 0].set_title('训练损失')
        axes[1, 0].set_xlabel('更新次数')
        axes[1, 0].set_ylabel('损失')
        axes[1, 0].grid(True, alpha=0.3)

    # 奖励分布
    axes[1, 1].hist(rewards, bins=50, alpha=0.7,
                    color='purple', edgecolor='black')
    axes[1, 1].set_title('奖励分布')
    axes[1, 1].set_xlabel('奖励')
    axes[1, 1].set_ylabel('频次')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练结果图已保存到: {save_path}")

    plt.show()


def save_training_stats(rewards, lengths, losses, algorithm, save_path):
    """保存训练统计"""
    stats = {
        'algorithm': algorithm,
        'episodes': len(rewards),
        'total_steps': sum(lengths),
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'max_reward': np.max(rewards),
        'min_reward': np.min(rewards),
        'mean_length': np.mean(lengths),
        'std_length': np.std(lengths),
        'final_epsilon': None,  # 对于DQN
        'mean_loss': np.mean(losses) if losses else 0
    }

    # 保存为numpy数组
    np.savez(save_path,
             rewards=np.array(rewards),
             lengths=np.array(lengths),
             losses=np.array(losses) if losses else np.array([]),
             stats=stats)

    print(f"训练统计已保存到: {save_path}")

    # 打印统计信息
    print("\n训练统计:")
    print(f"算法: {stats['algorithm'].upper()}")
    print(f"总回合数: {stats['episodes']}")
    print(f"总步数: {stats['total_steps']}")
    print(f"平均奖励: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"最大奖励: {stats['max_reward']:.2f}")
    print(f"最小奖励: {stats['min_reward']:.2f}")
    print(f"平均回合长度: {stats['mean_length']:.2f} ± {stats['std_length']:.2f}")
    if losses:
        print(f"平均损失: {stats['mean_loss']:.4f}")


def main():
    """主函数"""
    args = parse_args()

    print("=" * 60)
    print("强化学习训练马里奥游戏")
    print("=" * 60)
    print(f"算法: {args.algorithm.upper()}")
    print(f"训练回合数: {args.episodes}")
    print(f"游戏世界: {args.world}-{args.stage}")
    print(f"渲染模式: {'开启' if args.render else '关闭'}")
    print("=" * 60)

    # 设置设备
    device = setup_device(args.device)

    # 创建环境
    env = create_mario_env(world=args.world, stage=args.stage)

    print(f"环境: {env}")
    print(f"观察空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    print(f"动作含义: {env.env.get_action_meanings()}")

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = create_agent(args.algorithm, state_shape, n_actions, device)

    # 加载已有模型
    if args.load_model and os.path.exists(args.load_model):
        agent.load_model(args.load_model)
        print(f"已加载模型: {args.load_model}")

    # 创建训练器
    trainer = create_trainer(args.algorithm, agent, env, device)

    # 设置模型保存路径
    if args.model_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.model_path = f"models/{args.algorithm}_mario_{timestamp}.pth"

    # 开始训练
    print(f"\n开始训练...")
    start_time = datetime.now()

    try:
        # 在训练循环中添加渲染逻辑
        for episode in range(args.episodes):
            state = env.reset()
            total_reward = 0
            done = False

            while not done:
                if args.render:
                    env.render()  # 渲染游戏画面

                action = agent.act(state)
                next_state, reward, done, info = env.step(action)

                agent.learn(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

            print(
                f"Episode {episode + 1}/{args.episodes}, Total Reward: {total_reward}")

        end_time = datetime.now()
        training_time = end_time - start_time

        print(f"\n训练完成!")
        print(f"训练时间: {training_time}")

        # 保存最终模型
        agent.save_model(args.model_path)
        print(f"最终模型已保存到: {args.model_path}")

        # 保存训练统计
        stats_path = args.model_path.replace('.pth', '_stats.npz')
        save_training_stats(rewards, lengths, losses,
                            args.algorithm, stats_path)

        # 绘制训练结果
        plot_path = args.model_path.replace('.pth', '_results.png')
        plot_training_results(rewards, lengths, losses,
                              args.algorithm, plot_path)

    except KeyboardInterrupt:
        print("\n训练被用户中断")
        # 保存当前模型
        agent.save_model(args.model_path)
        print(f"当前模型已保存到: {args.model_path}")

    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理资源
        env.close()
        print("环境已关闭")


if __name__ == "__main__":
    main()
