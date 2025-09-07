#!/usr/bin/env python3
"""
强化学习测试脚本
用于测试训练好的DQN或PPO模型
"""

import argparse
import os
import torch
import numpy as np
import time
from mario_env import create_mario_env
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='测试训练好的强化学习模型')

    parser.add_argument('--algorithm', type=str, required=True,
                        choices=['dqn', 'ppo'], help='算法类型')
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型文件路径')
    parser.add_argument('--world', type=int, default=1,
                        help='游戏世界编号 (1-8)')
    parser.add_argument('--stage', type=int, default=1,
                        help='游戏关卡编号 (1-4)')
    parser.add_argument('--episodes', type=int, default=5,
                        help='测试回合数')
    parser.add_argument('--render', action='store_true',
                        help='是否渲染游戏画面')
    parser.add_argument('--delay', type=float, default=0.1,
                        help='动作执行延迟 (秒)')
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
    return device


def create_agent(algorithm, state_shape, n_actions, device):
    """创建智能体"""
    if algorithm == 'dqn':
        agent = DQNAgent(state_shape, n_actions, device)
    elif algorithm == 'ppo':
        agent = PPOAgent(state_shape, n_actions, device)
    else:
        raise ValueError(f"不支持的算法: {algorithm}")

    return agent


def test_episode(agent, env, episode, render=False, delay=0.1):
    """测试一个回合"""
    state = env.reset()
    total_reward = 0
    steps = 0
    max_x_pos = 0

    print(f"回合 {episode + 1} 开始...")

    done = False
    while not done:
        if render:
            env.render()
            time.sleep(delay)

        # 选择动作 (测试时不使用探索)
        if isinstance(agent, DQNAgent):
            action = agent.select_action(state, training=False)
        else:  # PPO
            action, _, _ = agent.select_action(state, training=False)

        # 执行动作
        next_state, reward, done, info = env.step(action)

        # 更新统计
        total_reward += reward
        steps += 1
        x_pos = info.get('x_pos', 0)
        max_x_pos = max(max_x_pos, x_pos)

        # 获取游戏信息
        lives = info.get('lives', 3)
        score = info.get('score', 0)
        time_left = info.get('time', 400)
        flag_get = info.get('flag_get', False)

        # 打印进度
        if steps % 100 == 0:
            print(
                f"  步骤 {steps}: 位置={x_pos}, 奖励={reward:.2f}, 生命={lives}, 分数={score}")

        state = next_state

        # 防止无限循环
        if steps > 10000:
            print("  达到最大步数限制，回合结束")
            break

    # 回合结果
    print(f"  回合 {episode + 1} 结束:")
    print(f"    总步数: {steps}")
    print(f"    总奖励: {total_reward:.2f}")
    print(f"    最大位置: {max_x_pos}")
    print(f"    最终分数: {score}")
    print(f"    剩余生命: {lives}")
    print(f"    剩余时间: {time_left}")
    print(f"    是否完成: {'是' if flag_get else '否'}")

    return {
        'steps': steps,
        'total_reward': total_reward,
        'max_x_pos': max_x_pos,
        'final_score': score,
        'final_lives': lives,
        'time_left': time_left,
        'completed': flag_get
    }


def print_action_meanings(env):
    """打印动作含义"""
    action_meanings = env.env.get_action_meanings()
    print("\n动作含义:")
    for action_id, meaning in action_meanings.items():
        print(f"  {action_id}: {meaning}")


def main():
    """主函数"""
    args = parse_args()

    print("=" * 60)
    print("强化学习模型测试")
    print("=" * 60)
    print(f"算法: {args.algorithm.upper()}")
    print(f"模型路径: {args.model_path}")
    print(f"游戏世界: {args.world}-{args.stage}")
    print(f"测试回合数: {args.episodes}")
    print(f"渲染模式: {'开启' if args.render else '关闭'}")
    print(f"动作延迟: {args.delay}秒")
    print("=" * 60)

    # 检查模型文件
    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件不存在: {args.model_path}")
        return

    # 设置设备
    device = setup_device(args.device)

    # 创建环境
    render_mode = 'human' if args.render else None
    env = create_mario_env(
        world=args.world, stage=args.stage, render_mode=render_mode)

    print(f"环境: {env}")
    print(f"观察空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")

    # 打印动作含义
    print_action_meanings(env)

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = create_agent(args.algorithm, state_shape, n_actions, device)

    # 加载模型
    print(f"\n加载模型: {args.model_path}")
    agent.load_model(args.model_path)

    # 开始测试
    print(f"\n开始测试 {args.episodes} 个回合...")
    start_time = time.time()

    episode_results = []

    try:
        for episode in range(args.episodes):
            result = test_episode(agent, env, episode, args.render, args.delay)
            episode_results.append(result)

            print("-" * 40)

            # 如果渲染模式，给用户时间观察
            if args.render and episode < args.episodes - 1:
                input("按回车键继续下一个回合...")

    except KeyboardInterrupt:
        print("\n测试被用户中断")

    finally:
        # 清理资源
        env.close()
        print("环境已关闭")

    # 测试完成
    end_time = time.time()
    test_time = end_time - start_time

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
    print(f"测试时间: {test_time:.2f}秒")

    # 统计结果
    if episode_results:
        total_steps = sum(r['steps'] for r in episode_results)
        total_rewards = [r['total_reward'] for r in episode_results]
        max_positions = [r['max_x_pos'] for r in episode_results]
        final_scores = [r['final_score'] for r in episode_results]
        completed_count = sum(1 for r in episode_results if r['completed'])

        print(f"\n测试统计:")
        print(f"总回合数: {len(episode_results)}")
        print(f"总步数: {total_steps}")
        print(
            f"平均奖励: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
        print(f"最大奖励: {np.max(total_rewards):.2f}")
        print(f"最小奖励: {np.min(total_rewards):.2f}")
        print(
            f"平均最大位置: {np.mean(max_positions):.2f} ± {np.std(max_positions):.2f}")
        print(
            f"平均最终分数: {np.mean(final_scores):.2f} ± {np.std(final_scores):.2f}")
        print(
            f"完成关卡数: {completed_count}/{len(episode_results)} ({completed_count/len(episode_results)*100:.1f}%)")

        # 保存测试结果
        results_path = args.model_path.replace('.pth', '_test_results.npz')
        np.savez(results_path,
                 episode_results=episode_results,
                 total_steps=total_steps,
                 total_rewards=total_rewards,
                 max_positions=max_positions,
                 final_scores=final_scores,
                 completed_count=completed_count,
                 test_time=test_time)
        print(f"\n测试结果已保存到: {results_path}")


if __name__ == "__main__":
    main()
