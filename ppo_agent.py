import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
import os


class PPONetwork(nn.Module):
    """
    PPO网络
    包含策略网络和价值网络
    """

    def __init__(self, input_shape, n_actions):
        """
        初始化网络

        Args:
            input_shape: 输入形状 (channels, height, width)
            n_actions: 动作数量
        """
        super(PPONetwork, self).__init__()

        # 共享特征提取层
        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # 计算卷积层输出大小
        conv_out_size = self._get_conv_out_size(input_shape)

        # 共享全连接层
        self.shared_fc = nn.Linear(conv_out_size, 512)

        # 策略头 (Actor)
        self.policy_fc = nn.Linear(512, 256)
        self.policy_out = nn.Linear(256, n_actions)

        # 价值头 (Critic)
        self.value_fc = nn.Linear(512, 256)
        self.value_out = nn.Linear(256, 1)

        # 权重初始化
        self._initialize_weights()

    def _get_conv_out_size(self, shape):
        """计算卷积层输出大小"""
        x = torch.zeros(1, *shape)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return int(np.prod(x.size()))

    def _initialize_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        """前向传播"""
        # 特征提取
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.view(x.size(0), -1)  # 展平
        x = F.relu(self.shared_fc(x))

        # 策略输出
        policy = F.relu(self.policy_fc(x))
        policy_logits = self.policy_out(policy)

        # 价值输出
        value = F.relu(self.value_fc(x))
        value_out = self.value_out(value)

        return policy_logits, value_out

    def get_policy(self, x):
        """获取策略分布"""
        policy_logits, _ = self.forward(x)
        return F.softmax(policy_logits, dim=-1)

    def get_value(self, x):
        """获取状态价值"""
        _, value = self.forward(x)
        return value


class PPOMemory:
    """
    PPO经验存储
    存储轨迹数据
    """

    def __init__(self):
        """初始化存储"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def push(self, state, action, reward, value, log_prob, done):
        """添加经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def clear(self):
        """清空存储"""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO智能体
    实现近端策略优化算法
    """

    def __init__(self, state_shape, n_actions, device='cpu'):
        """
        初始化PPO智能体

        Args:
            state_shape: 状态形状
            n_actions: 动作数量
            device: 计算设备
        """
        self.device = device
        self.state_shape = state_shape
        self.n_actions = n_actions

        # 网络
        self.network = PPONetwork(state_shape, n_actions).to(device)

        # 优化器
        self.optimizer = optim.Adam(self.network.parameters(), lr=0.0003)

        # 超参数
        self.gamma = 0.99  # 折扣因子
        self.gae_lambda = 0.95  # GAE参数
        self.clip_ratio = 0.2  # PPO裁剪参数
        self.value_loss_coef = 0.5  # 价值损失系数
        self.entropy_coef = 0.01  # 熵系数
        self.max_grad_norm = 0.5  # 最大梯度范数

        # 经验存储
        self.memory = PPOMemory()

        # 训练计数
        self.steps = 0

    def select_action(self, state, training=True):
        """
        选择动作

        Args:
            state: 当前状态
            training: 是否处于训练模式

        Returns:
            选择的动作、log概率、价值
        """
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            policy_logits, value = self.network(state)

            # 创建动作分布
            action_probs = F.softmax(policy_logits, dim=-1)
            action_dist = torch.distributions.Categorical(action_probs)

            if training:
                action = action_dist.sample()
            else:
                action = torch.argmax(action_probs, dim=-1)

            log_prob = action_dist.log_prob(action)

            return action.item(), log_prob.item(), value.item()

    def store_experience(self, state, action, reward, value, log_prob, done):
        """存储经验"""
        self.memory.push(state, action, reward, value, log_prob, done)

    def compute_gae(self, rewards, values, dones, next_value=0):
        """
        计算广义优势估计 (GAE)

        Args:
            rewards: 奖励序列
            values: 价值序列
            dones: 完成标志序列
            next_value: 下一个状态的价值

        Returns:
            优势估计和回报
        """
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        last_value = next_value

        for t in reversed(range(len(rewards))):
            if dones[t]:
                delta = rewards[t] - values[t]
                last_advantage = delta
            else:
                delta = rewards[t] + self.gamma * last_value - values[t]
                last_advantage = delta + self.gamma * self.gae_lambda * last_advantage

            advantages[t] = last_advantage
            last_value = values[t]

        returns = advantages + values
        return advantages, returns

    def train(self, states, actions, old_log_probs, advantages, returns):
        """
        训练网络

        Args:
            states: 状态序列
            actions: 动作序列
            old_log_probs: 旧的对数概率
            advantages: 优势估计
            returns: 回报
        """
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # 标准化优势
        advantages = (advantages - advantages.mean()) / \
            (advantages.std() + 1e-8)

        # 前向传播
        policy_logits, values = self.network(states)
        action_probs = F.softmax(policy_logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)

        new_log_probs = action_dist.log_prob(actions)
        entropy = action_dist.entropy().mean()

        # 计算比率
        ratio = torch.exp(new_log_probs - old_log_probs)

        # PPO裁剪目标
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_ratio,
                            1 + self.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # 价值损失
        value_loss = F.mse_loss(values.squeeze(), returns)

        # 总损失
        total_loss = (policy_loss +
                      self.value_loss_coef * value_loss -
                      self.entropy_coef * entropy)

        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), self.max_grad_norm)

        self.optimizer.step()

        self.steps += 1

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item(),
            'total_loss': total_loss.item()
        }

    def save_model(self, filepath):
        """保存模型"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps': self.steps
        }, filepath)

    def load_model(self, filepath):
        """加载模型"""
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.network.load_state_dict(checkpoint['network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.steps = checkpoint['steps']
            print(f"模型已从 {filepath} 加载")
        else:
            print(f"模型文件 {filepath} 不存在")


class PPOTrainer:
    """
    PPO训练器
    管理训练过程
    """

    def __init__(self, agent, env, device='cpu'):
        """
        初始化训练器

        Args:
            agent: PPO智能体
            env: 训练环境
            device: 计算设备
        """
        self.agent = agent
        self.env = env
        self.device = device

        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_losses = []

        # 训练参数
        self.update_every = 2048  # 每收集多少步更新一次
        self.epochs_per_update = 4  # 每次更新的训练轮数

    def collect_episode(self):
        """收集一个回合的经验"""
        state = self.env.reset()
        total_reward = 0
        steps = 0

        done = False
        while not done:
            # 选择动作
            action, log_prob, value = self.agent.select_action(
                state, training=True)

            # 执行动作
            next_state, reward, done, info = self.env.step(action)

            # 存储经验
            self.agent.store_experience(
                state, action, reward, value, log_prob, done)

            state = next_state
            total_reward += reward
            steps += 1

            # 防止无限循环
            if steps > 10000:
                break

        return total_reward, steps

    def train(self, n_episodes, save_every=100, model_path="models/ppo_mario.pth"):
        """
        训练多个回合

        Args:
            n_episodes: 训练回合数
            save_every: 保存模型的频率
            model_path: 模型保存路径
        """
        print(f"开始训练 {n_episodes} 个回合...")

        episode = 0
        total_steps = 0

        while episode < n_episodes:
            # 收集经验
            reward, length = self.collect_episode()
            total_steps += length

            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            episode += 1

            # 当收集足够的经验时进行训练
            if len(self.agent.memory) >= self.update_every:
                # 获取经验数据
                states = np.array(self.agent.memory.states)
                actions = np.array(self.agent.memory.actions)
                rewards = np.array(self.agent.memory.rewards)
                values = np.array(self.agent.memory.values)
                log_probs = np.array(self.agent.memory.log_probs)
                dones = np.array(self.agent.memory.dones)

                # 计算GAE
                advantages, returns = self.agent.compute_gae(
                    rewards, values, dones)

                # 训练多个epoch
                total_loss = 0
                for _ in range(self.epochs_per_update):
                    loss_info = self.agent.train(
                        states, actions, log_probs, advantages, returns)
                    total_loss += loss_info['total_loss']

                avg_loss = total_loss / self.epochs_per_update
                self.episode_losses.append(avg_loss)

                # 清空经验存储
                self.agent.memory.clear()

                # 打印进度
                if episode % 10 == 0:
                    avg_reward = np.mean(self.episode_rewards[-10:])
                    avg_length = np.mean(self.episode_lengths[-10:])

                    print(f"回合 {episode}/{n_episodes} | "
                          f"奖励: {reward:.2f} | "
                          f"长度: {length} | "
                          f"损失: {avg_loss:.4f} | "
                          f"总步数: {total_steps}")

                # 保存模型
                if episode % save_every == 0:
                    self.agent.save_model(model_path)
                    print(f"模型已保存到 {model_path}")

        print("训练完成!")
        return self.episode_rewards, self.episode_lengths, self.episode_losses


if __name__ == "__main__":
    # 测试PPO智能体
    from mario_env import create_mario_env

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    agent = PPOAgent(state_shape, n_actions, device)

    # 创建训练器
    trainer = PPOTrainer(agent, env, device)

    # 训练
    rewards, lengths, losses = trainer.train(n_episodes=100)

    env.close()
