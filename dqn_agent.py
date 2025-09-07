import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
import os


class DQNNetwork(nn.Module):
    """
    深度Q网络
    使用卷积神经网络处理游戏图像输入
    """

    def __init__(self, input_shape, n_actions):
        """
        初始化网络

        Args:
            input_shape: 输入形状 (channels, height, width)
            n_actions: 动作数量
        """
        super(DQNNetwork, self).__init__()

        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # 计算卷积层输出大小
        conv_out_size = self._get_conv_out_size(input_shape)

        self.fc1 = nn.Linear(conv_out_size, 512)
        self.fc2 = nn.Linear(512, n_actions)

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
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.view(x.size(0), -1)  # 展平

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class ReplayBuffer:
    """
    经验回放缓冲区
    存储和采样训练数据
    """

    def __init__(self, capacity):
        """
        初始化缓冲区

        Args:
            capacity: 缓冲区容量
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """添加经验到缓冲区"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """随机采样经验"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        return (np.array(state),
                np.array(action),
                np.array(reward),
                np.array(next_state),
                np.array(done))

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    DQN智能体
    实现深度Q学习算法
    """

    def __init__(self, state_shape, n_actions, device='cpu'):
        """
        初始化DQN智能体

        Args:
            state_shape: 状态形状
            n_actions: 动作数量
            device: 计算设备
        """
        self.device = device
        self.state_shape = state_shape
        self.n_actions = n_actions

        # 网络
        self.q_network = DQNNetwork(state_shape, n_actions).to(device)
        self.target_network = DQNNetwork(state_shape, n_actions).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.00025)

        # 超参数
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.00025
        self.batch_size = 32
        self.update_target_every = 1000  # 目标网络更新频率

        # 经验回放
        self.memory = ReplayBuffer(100000)

        # 训练计数
        self.steps = 0

        # 损失函数
        self.criterion = nn.MSELoss()

    def select_action(self, state, training=True):
        """
        选择动作

        Args:
            state: 当前状态
            training: 是否处于训练模式

        Returns:
            选择的动作
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state)
            return q_values.argmax().item()

    def act(self, state):
        """
        代理方法，用于选择动作。

        Args:
            state: 当前状态

        Returns:
            动作编号
        """
        return self.select_action(state, training=True)

    def store_experience(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.push(state, action, reward, next_state, done)

    def train(self):
        """训练网络"""
        if len(self.memory) < self.batch_size:
            return

        # 采样经验
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size)

        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)

        # 当前Q值
        current_q_values = self.q_network(
            states).gather(1, actions.unsqueeze(1))

        # 目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)

        # 计算损失
        loss = self.criterion(current_q_values.squeeze(), target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)

        self.optimizer.step()

        # 更新目标网络
        if self.steps % self.update_target_every == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self.steps += 1

        return loss.item()

    def save_model(self, filepath):
        """保存模型"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps
        }, filepath)

    def load_model(self, filepath):
        """加载模型"""
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(
                checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            self.steps = checkpoint['steps']
            print(f"模型已从 {filepath} 加载")
        else:
            print(f"模型文件 {filepath} 不存在")

    def get_epsilon(self):
        """获取当前探索率"""
        return self.epsilon

    def set_epsilon(self, epsilon):
        """设置探索率"""
        self.epsilon = max(epsilon, self.epsilon_min)

    def learn(self, state, action, reward, next_state, done):
        """
        学习方法，用于更新 Q 网络。

        Args:
            state: 当前状态
            action: 执行动作
            reward: 获得奖励
            next_state: 下一状态
            done: 是否结束
        """
        self.store_experience(state, action, reward, next_state, done)
        self.train()


class DQNTrainer:
    """
    DQN训练器
    管理训练过程
    """

    def __init__(self, agent, env, device='cpu'):
        """
        初始化训练器

        Args:
            agent: DQN智能体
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

    def train_episode(self):
        """训练一个回合"""
        state = self.env.reset()
        total_reward = 0
        total_loss = 0
        steps = 0

        done = False
        while not done:
            # 选择动作
            action = self.agent.select_action(state, training=True)

            # 执行动作
            next_state, reward, done, info = self.env.step(action)

            # 存储经验
            self.agent.store_experience(
                state, action, reward, next_state, done)

            # 训练网络
            loss = self.agent.train()
            if loss is not None:
                total_loss += loss

            state = next_state
            total_reward += reward
            steps += 1

            # 防止无限循环
            if steps > 10000:
                break

        return total_reward, steps, total_loss

    def train(self, n_episodes, save_every=100, model_path="models/dqn_mario.pth"):
        """
        训练多个回合

        Args:
            n_episodes: 训练回合数
            save_every: 保存模型的频率
            model_path: 模型保存路径
        """
        print(f"开始训练 {n_episodes} 个回合...")

        for episode in range(n_episodes):
            reward, length, loss = self.train_episode()

            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            if loss > 0:
                self.episode_losses.append(loss)

            # 打印进度
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_length = np.mean(self.episode_lengths[-10:])
                avg_loss = np.mean(
                    self.episode_losses[-10:]) if self.episode_losses else 0

                print(f"回合 {episode + 1}/{n_episodes} | "
                      f"奖励: {reward:.2f} | "
                      f"长度: {length} | "
                      f"损失: {avg_loss:.4f} | "
                      f"探索率: {self.agent.get_epsilon():.3f}")

            # 保存模型
            if (episode + 1) % save_every == 0:
                self.agent.save_model(model_path)
                print(f"模型已保存到 {model_path}")

        print("训练完成!")
        return self.episode_rewards, self.episode_lengths, self.episode_losses


if __name__ == "__main__":
    # 测试DQN智能体
    from mario_env import create_mario_env

    # 创建环境
    env = create_mario_env(world=1, stage=1)

    # 创建智能体
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    agent = DQNAgent(state_shape, n_actions, device)

    # 创建训练器
    trainer = DQNTrainer(agent, env, device)

    # 训练
    rewards, lengths, losses = trainer.train(n_episodes=100)

    env.close()
