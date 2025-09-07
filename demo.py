#!/usr/bin/env python3
"""
强化学习马里奥游戏演示脚本
展示如何使用DQN和PPO算法训练和测试智能体
"""

import os
import sys
import time
from mario_env import create_mario_env
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent
from utils import create_models_directory, save_training_curves


def demo_environment():
    """演示游戏环境"""
    print("=" * 60)
    print("马里奥游戏环境演示")
    print("=" * 60)

    # 创建环境
    env = create_mario_env(world=1, stage=1, render_mode='human')

    print(f"环境: {env}")
    print(f"观察空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    print(f"动作含义: {env.env.get_action_meanings()}")

    # 演示随机动作
    print("\n演示随机动作 (5步)...")
    obs = env.reset()

    for i in range(5):
        action = env.env.get_random_action()
        obs, reward, done, info = env.step(action)

        print(f"步骤 {i+1}: 动作={action}, 奖励={reward:.2f}, 完成={done}")

        if done:
            break

        time.sleep(0.5)

    env.close()
    print("环境演示完成")


def demo_dqn_training():
    """演示DQN训练"""
    print("\n" + "=" * 60)
    print("DQN训练演示")
    print("=" * 60)

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n

    print(f"状态形状: {state_shape}")
    print(f"动作数量: {n_actions}")

    # 使用CPU进行演示
    device = 'cpu'
    agent = DQNAgent(state_shape, n_actions, device)

    print("开始训练演示 (10个回合)...")

    # 简单训练演示
    episode_rewards = []
    episode_lengths = []

    for episode in range(10):
        state = env.reset()
        total_reward = 0
        steps = 0

        done = False
        while not done and steps < 1000:  # 限制步数
            # 选择动作
            action = agent.select_action(state, training=True)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 存储经验
            agent.store_experience(state, action, reward, next_state, done)

            # 训练网络
            loss = agent.train()

            state = next_state
            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        print(f"回合 {episode + 1}: 奖励={total_reward:.2f}, 步数={steps}")

    env.close()

    # 保存训练曲线
    create_models_directory()
    save_path = "models/demo_dqn_training.png"
    save_training_curves(episode_rewards, episode_lengths,
                         [], "DQN", save_path)

    print(f"DQN训练演示完成，训练曲线已保存到: {save_path}")


def demo_ppo_training():
    """演示PPO训练"""
    print("\n" + "=" * 60)
    print("PPO训练演示")
    print("=" * 60)

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n

    print(f"状态形状: {state_shape}")
    print(f"动作数量: {n_actions}")

    # 使用CPU进行演示
    device = 'cpu'
    agent = PPOAgent(state_shape, n_actions, device)

    print("开始训练演示 (收集经验并训练)...")

    # 收集经验
    episode_rewards = []
    episode_lengths = []

    # 收集几个回合的经验
    for episode in range(3):
        state = env.reset()
        total_reward = 0
        steps = 0

        done = False
        while not done and steps < 1000:
            # 选择动作
            action, log_prob, value = agent.select_action(state, training=True)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 存储经验
            agent.store_experience(state, action, reward,
                                   value, log_prob, done)

            state = next_state
            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        print(f"回合 {episode + 1}: 奖励={total_reward:.2f}, 步数={steps}")

    # 训练网络
    if len(agent.memory) > 0:
        print(f"\n开始训练，经验数量: {len(agent.memory)}")

        # 获取经验数据
        states = agent.memory.states
        actions = agent.memory.actions
        rewards = agent.memory.rewards
        values = agent.memory.values
        log_probs = agent.memory.log_probs
        dones = agent.memory.dones

        # 计算GAE
        advantages, returns = agent.compute_gae(rewards, values, dones)

        # 训练
        for epoch in range(3):
            loss_info = agent.train(
                states, actions, log_probs, advantages, returns)
            print(f"训练轮次 {epoch + 1}: 总损失={loss_info['total_loss']:.4f}")

    env.close()

    # 保存训练曲线
    create_models_directory()
    save_path = "models/demo_ppo_training.png"
    save_training_curves(episode_rewards, episode_lengths,
                         [], "PPO", save_path)

    print(f"PPO训练演示完成，训练曲线已保存到: {save_path}")


def demo_model_saving_loading():
    """演示模型保存和加载"""
    print("\n" + "=" * 60)
    print("模型保存和加载演示")
    print("=" * 60)

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 创建DQN智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    device = 'cpu'

    agent = DQNAgent(state_shape, n_actions, device)

    # 保存模型
    create_models_directory()
    model_path = "models/demo_dqn_model.pth"
    agent.save_model(model_path)
    print(f"模型已保存到: {model_path}")

    # 创建新的智能体并加载模型
    new_agent = DQNAgent(state_shape, n_actions, device)
    new_agent.load_model(model_path)
    print("模型已加载到新智能体")

    # 测试两个智能体是否相同
    test_state = env.reset()

    with torch.no_grad():
        test_state_tensor = torch.FloatTensor(
            test_state).unsqueeze(0).to(device)

        # 获取Q值
        q_values_1 = agent.q_network(test_state_tensor)
        q_values_2 = new_agent.q_network(test_state_tensor)

        # 比较
        if torch.allclose(q_values_1, q_values_2):
            print("✓ 模型保存和加载成功，两个智能体输出相同")
        else:
            print("✗ 模型保存和加载失败，两个智能体输出不同")

    env.close()
    print("模型保存和加载演示完成")


def demo_hyperparameter_tuning():
    """演示超参数调优"""
    print("\n" + "=" * 60)
    print("超参数调优演示")
    print("=" * 60)

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 测试不同的学习率
    learning_rates = [0.0001, 0.00025, 0.001]
    results = {}

    for lr in learning_rates:
        print(f"\n测试学习率: {lr}")

        # 创建智能体
        state_shape = env.observation_space.shape
        n_actions = env.action_space.n
        device = 'cpu'

        agent = DQNAgent(state_shape, n_actions, device)
        agent.optimizer = torch.optim.Adam(agent.q_network.parameters(), lr=lr)

        # 简单训练测试
        episode_rewards = []

        for episode in range(5):
            state = env.reset()
            total_reward = 0
            steps = 0

            done = False
            while not done and steps < 500:
                action = agent.select_action(state, training=True)
                next_state, reward, done, info = env.step(action)
                agent.store_experience(state, action, reward, next_state, done)

                loss = agent.train()

                state = next_state
                total_reward += reward
                steps += 1

            episode_rewards.append(total_reward)
            print(f"  回合 {episode + 1}: 奖励={total_reward:.2f}")

        results[f"lr_{lr}"] = {
            'rewards': episode_rewards,
            'mean_reward': sum(episode_rewards) / len(episode_rewards)
        }

        print(f"  平均奖励: {results[f'lr_{lr}']['mean_reward']:.2f}")

    env.close()

    # 比较结果
    print(f"\n超参数调优结果:")
    for lr_key, result in results.items():
        lr = lr_key.split('_')[1]
        print(f"学习率 {lr}: 平均奖励 = {result['mean_reward']:.2f}")

    # 找到最佳学习率
    best_lr = max(results.keys(), key=lambda k: results[k]['mean_reward'])
    best_lr_value = best_lr.split('_')[1]
    print(f"\n最佳学习率: {best_lr_value}")

    print("超参数调优演示完成")


def main():
    """主函数"""
    print("强化学习马里奥游戏演示")
    print("这个演示将展示项目的各个功能")

    try:
        # 1. 环境演示
        demo_environment()

        # 2. DQN训练演示
        demo_dqn_training()

        # 3. PPO训练演示
        demo_ppo_training()

        # 4. 模型保存和加载演示
        demo_model_saving_loading()

        # 5. 超参数调优演示
        demo_hyperparameter_tuning()

        print("\n" + "=" * 60)
        print("所有演示完成!")
        print("=" * 60)
        print("现在你可以:")
        print("1. 使用 train.py 进行完整训练")
        print("2. 使用 test.py 测试训练好的模型")
        print("3. 修改超参数进行实验")
        print("4. 尝试不同的游戏关卡")

    except KeyboardInterrupt:
        print("\n演示被用户中断")
    except Exception as e:
        print(f"\n演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
