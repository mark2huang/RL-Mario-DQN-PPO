"""
工具函数模块
包含强化学习训练和测试的辅助功能
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from datetime import datetime


def create_models_directory():
    """创建模型保存目录"""
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        print(f"创建目录: {models_dir}")
    return models_dir


def save_training_curves(rewards, lengths, losses, algorithm, save_path):
    """
    保存训练曲线图

    Args:
        rewards: 奖励列表
        lengths: 回合长度列表
        losses: 损失列表
        algorithm: 算法名称
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{algorithm.upper()} 训练曲线', fontsize=16)

    # 奖励曲线
    axes[0, 0].plot(rewards, alpha=0.6, color='blue', linewidth=1)
    if len(rewards) > 10:
        # 移动平均
        window = min(20, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(rewards)), moving_avg,
                        color='red', linewidth=2, label=f'{window}回合移动平均')
        axes[0, 0].legend()

    axes[0, 0].set_title('回合奖励')
    axes[0, 0].set_xlabel('回合')
    axes[0, 0].set_ylabel('奖励')
    axes[0, 0].grid(True, alpha=0.3)

    # 回合长度
    axes[0, 1].plot(lengths, alpha=0.6, color='green', linewidth=1)
    if len(lengths) > 10:
        window = min(20, len(lengths) // 10)
        moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window-1, len(lengths)), moving_avg,
                        color='red', linewidth=2, label=f'{window}回合移动平均')
        axes[0, 1].legend()

    axes[0, 1].set_title('回合长度')
    axes[0, 1].set_xlabel('回合')
    axes[0, 1].set_ylabel('步数')
    axes[0, 1].grid(True, alpha=0.3)

    # 损失曲线
    if losses:
        axes[1, 0].plot(losses, alpha=0.6, color='orange', linewidth=1)
        if len(losses) > 10:
            window = min(20, len(losses) // 10)
            moving_avg = np.convolve(
                losses, np.ones(window)/window, mode='valid')
            axes[1, 0].plot(range(window-1, len(losses)), moving_avg,
                            color='red', linewidth=2, label=f'{window}次更新移动平均')
            axes[1, 0].legend()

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

    # 添加统计信息
    stats_text = f"""
    总回合数: {len(rewards)}
    平均奖励: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}
    最大奖励: {np.max(rewards):.2f}
    最小奖励: {np.min(rewards):.2f}
    平均长度: {np.mean(lengths):.2f} ± {np.std(lengths):.2f}
    """
    axes[1, 1].text(0.02, 0.98, stats_text, transform=axes[1, 1].transAxes,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"训练曲线已保存到: {save_path}")


def compare_algorithms(results_dict, save_path=None):
    """
    比较不同算法的性能

    Args:
        results_dict: 字典，键为算法名，值为结果数据
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('算法性能比较', fontsize=16)

    colors = ['blue', 'red', 'green', 'orange', 'purple']

    # 奖励比较
    for i, (algo, results) in enumerate(results_dict.items()):
        rewards = results['rewards']
        color = colors[i % len(colors)]

        # 绘制奖励曲线
        axes[0, 0].plot(rewards, alpha=0.6, color=color,
                        label=algo.upper(), linewidth=1)

        # 移动平均
        if len(rewards) > 10:
            window = min(20, len(rewards) // 10)
            moving_avg = np.convolve(
                rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(range(window-1, len(rewards)), moving_avg,
                            color=color, linewidth=2, alpha=0.8)

    axes[0, 0].set_title('回合奖励比较')
    axes[0, 0].set_xlabel('回合')
    axes[0, 0].set_ylabel('奖励')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 回合长度比较
    for i, (algo, results) in enumerate(results_dict.items()):
        lengths = results['lengths']
        color = colors[i % len(colors)]

        axes[0, 1].plot(lengths, alpha=0.6, color=color,
                        label=algo.upper(), linewidth=1)

        if len(lengths) > 10:
            window = min(20, len(lengths) // 10)
            moving_avg = np.convolve(
                lengths, np.ones(window)/window, mode='valid')
            axes[0, 1].plot(range(window-1, len(lengths)), moving_avg,
                            color=color, linewidth=2, alpha=0.8)

    axes[0, 1].set_title('回合长度比较')
    axes[0, 1].set_xlabel('回合')
    axes[0, 1].set_ylabel('步数')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 奖励分布比较
    for i, (algo, results) in enumerate(results_dict.items()):
        rewards = results['rewards']
        color = colors[i % len(colors)]

        axes[1, 0].hist(rewards, bins=30, alpha=0.5, color=color,
                        label=algo.upper(), edgecolor='black')

    axes[1, 0].set_title('奖励分布比较')
    axes[1, 0].set_xlabel('奖励')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 性能统计比较
    algorithms = list(results_dict.keys())
    mean_rewards = [np.mean(results_dict[algo]['rewards'])
                    for algo in algorithms]
    std_rewards = [np.std(results_dict[algo]['rewards'])
                   for algo in algorithms]
    mean_lengths = [np.mean(results_dict[algo]['lengths'])
                    for algo in algorithms]

    x = np.arange(len(algorithms))
    width = 0.35

    bars1 = axes[1, 1].bar(x - width/2, mean_rewards, width, label='平均奖励',
                           yerr=std_rewards, capsize=5, alpha=0.7)
    bars2 = axes[1, 1].bar(x + width/2, mean_lengths,
                           width, label='平均长度', alpha=0.7)

    axes[1, 1].set_title('性能统计比较')
    axes[1, 1].set_xlabel('算法')
    axes[1, 1].set_ylabel('数值')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([algo.upper() for algo in algorithms])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom')

    for bar in bars2:
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"算法比较图已保存到: {save_path}")

    plt.show()


def load_training_results(file_path):
    """
    加载训练结果文件

    Args:
        file_path: 结果文件路径

    Returns:
        结果数据字典
    """
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return None

    try:
        data = np.load(file_path, allow_pickle=True)
        results = {}

        for key in data.keys():
            if key == 'stats':
                results[key] = data[key].item()
            else:
                results[key] = data[key]

        return results
    except Exception as e:
        print(f"加载文件失败: {e}")
        return None


def print_training_summary(results):
    """
    打印训练结果摘要

    Args:
        results: 训练结果数据
    """
    if not results:
        print("没有可用的训练结果")
        return

    print("\n" + "=" * 60)
    print("训练结果摘要")
    print("=" * 60)

    if 'stats' in results:
        stats = results['stats']
        print(f"算法: {stats.get('algorithm', 'Unknown').upper()}")
        print(f"总回合数: {stats.get('episodes', 0)}")
        print(f"总步数: {stats.get('total_steps', 0)}")
        print(
            f"平均奖励: {stats.get('mean_reward', 0):.2f} ± {stats.get('std_reward', 0):.2f}")
        print(f"最大奖励: {stats.get('max_reward', 0):.2f}")
        print(f"最小奖励: {stats.get('min_reward', 0):.2f}")
        print(
            f"平均回合长度: {stats.get('mean_length', 0):.2f} ± {stats.get('std_length', 0):.2f}")
        if 'mean_loss' in stats:
            print(f"平均损失: {stats.get('mean_loss', 0):.4f}")

    if 'rewards' in results:
        rewards = results['rewards']
        print(f"\n奖励统计:")
        print(f"  最近10回合平均: {np.mean(rewards[-10:]):.2f}")
        print(f"  最近50回合平均: {np.mean(rewards[-50:]):.2f}")
        print(
            f"  整体趋势: {'上升' if np.mean(rewards[-10:]) > np.mean(rewards[:10]) else '下降'}")

    print("=" * 60)


def create_experiment_log(experiment_name, config):
    """
    创建实验日志

    Args:
        experiment_name: 实验名称
        config: 配置参数

    Returns:
        日志文件路径
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = "experiments"

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"实验名称: {experiment_name}\n")
        f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n")
        f.write("配置参数:\n")
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")
        f.write("=" * 50 + "\n")

    print(f"实验日志已创建: {log_file}")
    return log_file


def log_experiment_result(log_file, result_type, data):
    """
    记录实验结果

    Args:
        log_file: 日志文件路径
        result_type: 结果类型
        data: 结果数据
    """
    if not os.path.exists(log_file):
        print(f"日志文件不存在: {log_file}")
        return

    timestamp = datetime.now().strftime("%H:%M:%S")

    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"\n[{timestamp}] {result_type}:\n")
        if isinstance(data, dict):
            for key, value in data.items():
                f.write(f"  {key}: {value}\n")
        else:
            f.write(f"  {data}\n")
        f.write("-" * 30 + "\n")


if __name__ == "__main__":
    # 测试工具函数
    print("工具函数模块测试")

    # 创建模型目录
    create_models_directory()

    # 创建实验日志
    config = {
        'algorithm': 'dqn',
        'episodes': 1000,
        'learning_rate': 0.00025,
        'gamma': 0.99
    }

    log_file = create_experiment_log("test_experiment", config)

    # 记录一些结果
    log_experiment_result(log_file, "训练开始", "开始训练DQN智能体")
    log_experiment_result(
        log_file, "训练完成", {"episodes": 1000, "final_reward": 150.5})

    print("工具函数测试完成")
