import gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
import numpy as np
import cv2
from collections import deque
import random


class MarioEnvironment:
    """
    马里奥游戏环境封装类
    包含图像预处理、奖励设计和动作空间管理
    """

    def __init__(self, world=1, stage=1):
        """
        初始化马里奥环境

        Args:
            world: 世界编号 (1-8)
            stage: 关卡编号 (1-4)
        """
        # 创建基础环境
        self.env = gym_super_mario_bros.make(
            f'SuperMarioBros-{world}-{stage}-v0')

        # 包装动作空间为简单动作
        self.env = JoypadSpace(self.env, SIMPLE_MOVEMENT)

        # 环境参数
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

        # 状态预处理参数
        self.frame_stack = 4  # 堆叠帧数
        self.frame_skip = 4   # 跳帧数
        self.frame_buffer = deque(maxlen=self.frame_stack)

        # 奖励相关
        self.last_score = 0
        self.last_x_pos = 0
        self.last_y_pos = 0
        self.last_lives = 3

        # 动作映射
        self.action_meanings = {
            0: "NOOP",
            1: "RIGHT",
            2: "LEFT",
            3: "DOWN",
            4: "UP",
            5: "A",      # 跳跃
            6: "B"       # 加速
        }

    def reset(self):
        """重置环境"""
        obs = self.env.reset()
        self.last_score = 0
        self.last_x_pos = 0
        self.last_y_pos = 0
        self.last_lives = 3

        # 初始化帧缓冲区
        self.frame_buffer.clear()
        for _ in range(self.frame_stack):
            self.frame_buffer.append(self._preprocess_frame(obs))

        return self._get_stacked_frames()

    def step(self, action):
        """执行动作"""
        total_reward = 0

        # 跳帧执行
        for _ in range(self.frame_skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward

            if done:
                break

        # 计算额外奖励
        extra_reward = self._calculate_extra_reward(info)
        total_reward += extra_reward

        # 更新状态
        self.last_score = info.get('score', 0)
        self.last_x_pos = info.get('x_pos', 0)
        self.last_y_pos = info.get('y_pos', 0)
        self.last_lives = info.get('lives', 3)

        # 预处理观察
        processed_obs = self._preprocess_frame(obs)
        self.frame_buffer.append(processed_obs)

        # 检查是否死亡
        if info.get('lives', 3) < self.last_lives:
            total_reward -= 100  # 死亡惩罚

        return self._get_stacked_frames(), total_reward, done, info

    def _preprocess_frame(self, frame):
        """
        预处理游戏帧

        Args:
            frame: 原始游戏帧

        Returns:
            预处理后的帧
        """
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # 调整大小
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)

        # 归一化到 [0, 1]
        normalized = resized / 255.0

        return normalized

    def _get_stacked_frames(self):
        """获取堆叠的帧"""
        return np.array(list(self.frame_buffer))

    def _calculate_extra_reward(self, info):
        """
        计算额外奖励

        Args:
            info: 环境信息字典

        Returns:
            额外奖励值
        """
        extra_reward = 0

        # 前进奖励
        x_pos = info.get('x_pos', 0)
        if x_pos > self.last_x_pos:
            extra_reward += (x_pos - self.last_x_pos) * 0.1

        # 存活奖励
        lives = info.get('lives', 3)
        if lives > 0:
            extra_reward += 1

        # 完成关卡奖励
        if info.get('flag_get', False):
            extra_reward += 1000

        return extra_reward

    def render(self):
        """渲染环境"""
        return self.env.render()

    def close(self):
        """关闭环境"""
        self.env.close()

    def get_action_meanings(self):
        """获取动作含义"""
        return self.action_meanings

    def get_random_action(self):
        """获取随机动作"""
        return self.action_space.sample()


class MarioEnvironmentWrapper(gym.Wrapper):
    """
    马里奥环境的Gym包装器
    使环境符合Gym接口标准
    """

    def __init__(self, env):
        super().__init__(env)
        self.env = env

        # 重新定义观察空间和动作空间
        self.observation_space = gym.spaces.Box(
            low=0, high=1,
            shape=(env.frame_stack, 84, 84),
            dtype=np.float32
        )
        self.action_space = env.action_space

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()


def create_mario_env(world=1, stage=1):
    """
    创建马里奥环境的工厂函数

    Args:
        world: 世界编号
        stage: 关卡编号

    Returns:
        包装后的马里奥环境
    """
    env = MarioEnvironment(world, stage)
    return MarioEnvironmentWrapper(env)


if __name__ == "__main__":
    # 测试环境
    env = create_mario_env(world=1, stage=1)

    print(f"动作空间: {env.action_space}")
    print(f"观察空间: {env.observation_space}")
    print(f"动作含义: {env.env.get_action_meanings()}")

    obs = env.reset()
    print(f"观察形状: {obs.shape}")

    for i in range(10):
        action = env.get_random_action()
        obs, reward, done, info = env.step(action)
        print(f"步骤 {i}: 动作={action}, 奖励={reward:.2f}, 完成={done}")

        if done:
            break

    env.close()
