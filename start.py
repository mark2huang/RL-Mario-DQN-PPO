#!/usr/bin/env python3
"""
强化学习马里奥游戏启动脚本
提供交互式菜单，让用户选择不同的功能
"""

import os
import sys
import subprocess
from utils import create_models_directory


def print_banner():
    """打印项目横幅"""
    print("=" * 70)
    print("🎮 强化学习马里奥游戏 🎮")
    print("=" * 70)
    print("使用深度强化学习算法来训练AI玩超级马里奥兄弟游戏")
    print("支持DQN和PPO两种算法")
    print("=" * 70)


def print_menu():
    """打印主菜单"""
    print("\n📋 主菜单:")
    print("1. 🚀 快速开始 (运行演示)")
    print("2. 🎯 训练DQN智能体")
    print("3. 🎯 训练PPO智能体")
    print("4. 🧪 测试训练好的模型")
    print("5. 📊 查看训练结果")
    print("6. ⚙️  超参数调优")
    print("7. 📚 查看帮助信息")
    print("8. 🚪 退出")
    print("-" * 70)


def run_demo():
    """运行演示"""
    print("\n🎬 运行演示...")
    try:
        subprocess.run([sys.executable, "demo.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"演示运行失败: {e}")
    except FileNotFoundError:
        print("找不到demo.py文件")


def train_dqn():
    """训练DQN智能体"""
    print("\n🎯 训练DQN智能体")
    print("请输入训练参数:")

    try:
        episodes = input("训练回合数 (默认1000): ").strip()
        episodes = int(episodes) if episodes else 1000

        world = input("游戏世界编号 1-8 (默认1): ").strip()
        world = int(world) if world else 1

        stage = input("游戏关卡编号 1-4 (默认1): ").strip()
        stage = int(stage) if stage else 1

        render = input("是否渲染游戏画面? (y/n, 默认n): ").strip().lower()
        render = render == 'y'

        print(f"\n开始训练DQN智能体...")
        print(f"参数: 回合数={episodes}, 世界={world}, 关卡={stage}, 渲染={render}")

        cmd = [sys.executable, "train.py", "--algorithm", "dqn",
               "--episodes", str(episodes), "--world", str(world),
               "--stage", str(stage)]

        if render:
            cmd.append("--render")

        subprocess.run(cmd, check=True)

    except ValueError:
        print("输入参数无效")
    except subprocess.CalledProcessError as e:
        print(f"训练失败: {e}")
    except KeyboardInterrupt:
        print("\n训练被用户中断")


def train_ppo():
    """训练PPO智能体"""
    print("\n🎯 训练PPO智能体")
    print("请输入训练参数:")

    try:
        episodes = input("训练回合数 (默认1000): ").strip()
        episodes = int(episodes) if episodes else 1000

        world = input("游戏世界编号 1-8 (默认1): ").strip()
        world = int(world) if world else 1

        stage = input("游戏关卡编号 1-4 (默认1): ").strip()
        stage = int(stage) if stage else 1

        render = input("是否渲染游戏画面? (y/n, 默认n): ").strip().lower()
        render = render == 'y'

        print(f"\n开始训练PPO智能体...")
        print(f"参数: 回合数={episodes}, 世界={world}, 关卡={stage}, 渲染={render}")

        cmd = [sys.executable, "train.py", "--algorithm", "ppo",
               "--episodes", str(episodes), "--world", str(world),
               "--stage", str(stage)]

        if render:
            cmd.append("--render")

        subprocess.run(cmd, check=True)

    except ValueError:
        print("输入参数无效")
    except subprocess.CalledProcessError as e:
        print(f"训练失败: {e}")
    except KeyboardInterrupt:
        print("\n训练被用户中断")


def test_model():
    """测试训练好的模型"""
    print("\n🧪 测试训练好的模型")

    # 检查模型目录
    models_dir = "models"
    if not os.path.exists(models_dir):
        print("模型目录不存在，请先训练模型")
        return

    # 列出可用的模型文件
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]

    if not model_files:
        print("没有找到训练好的模型，请先训练模型")
        return

    print("可用的模型文件:")
    for i, model_file in enumerate(model_files):
        print(f"{i+1}. {model_file}")

    try:
        choice = input("\n请选择模型文件编号: ").strip()
        choice = int(choice) - 1

        if choice < 0 or choice >= len(model_files):
            print("选择无效")
            return

        selected_model = model_files[choice]
        model_path = os.path.join(models_dir, selected_model)

        # 确定算法类型
        if "dqn" in selected_model.lower():
            algorithm = "dqn"
        elif "ppo" in selected_model.lower():
            algorithm = "ppo"
        else:
            algorithm = input("无法确定算法类型，请输入 (dqn/ppo): ").strip().lower()
            if algorithm not in ["dqn", "ppo"]:
                print("算法类型无效")
                return

        # 测试参数
        episodes = input("测试回合数 (默认5): ").strip()
        episodes = int(episodes) if episodes else 5

        render = input("是否渲染游戏画面? (y/n, 默认n): ").strip().lower()
        render = render == 'y'

        delay = input("动作执行延迟秒数 (默认0.1): ").strip()
        delay = float(delay) if delay else 0.1

        print(f"\n开始测试模型...")
        print(f"模型: {selected_model}")
        print(f"算法: {algorithm}")
        print(f"回合数: {episodes}")
        print(f"渲染: {render}")
        print(f"延迟: {delay}秒")

        cmd = [sys.executable, "test.py", "--algorithm", algorithm,
               "--model_path", model_path, "--episodes", str(episodes),
               "--delay", str(delay)]

        if render:
            cmd.append("--render")

        subprocess.run(cmd, check=True)

    except ValueError:
        print("输入参数无效")
    except subprocess.CalledProcessError as e:
        print(f"测试失败: {e}")
    except KeyboardInterrupt:
        print("\n测试被用户中断")


def view_results():
    """查看训练结果"""
    print("\n📊 查看训练结果")

    # 检查结果文件
    models_dir = "models"
    if not os.path.exists(models_dir):
        print("模型目录不存在")
        return

    # 查找结果文件
    result_files = [f for f in os.listdir(
        models_dir) if f.endswith('_stats.npz')]

    if not result_files:
        print("没有找到训练结果文件")
        return

    print("可用的结果文件:")
    for i, result_file in enumerate(result_files):
        print(f"{i+1}. {result_file}")

    try:
        choice = input("\n请选择结果文件编号: ").strip()
        choice = int(choice) - 1

        if choice < 0 or choice >= len(result_files):
            print("选择无效")
            return

        selected_file = result_files[choice]
        file_path = os.path.join(models_dir, selected_file)

        # 加载并显示结果
        from utils import load_training_results, print_training_summary

        results = load_training_results(file_path)
        if results:
            print_training_summary(results)
        else:
            print("无法加载结果文件")

    except ValueError:
        print("输入参数无效")
    except Exception as e:
        print(f"查看结果失败: {e}")


def hyperparameter_tuning():
    """超参数调优"""
    print("\n⚙️  超参数调优")
    print("这个功能将帮助你找到最佳的超参数组合")

    try:
        algorithm = input("选择算法 (dqn/ppo): ").strip().lower()
        if algorithm not in ["dqn", "ppo"]:
            print("算法类型无效")
            return

        print(f"\n开始{algorithm.upper()}超参数调优...")

        # 运行超参数调优脚本
        cmd = [sys.executable, "demo.py"]
        subprocess.run(cmd, check=True)

    except subprocess.CalledProcessError as e:
        print(f"超参数调优失败: {e}")
    except KeyboardInterrupt:
        print("\n超参数调优被用户中断")


def show_help():
    """显示帮助信息"""
    print("\n📚 帮助信息")
    print("=" * 50)
    print("这个项目使用强化学习算法训练AI玩马里奥游戏")
    print("\n🎯 支持的算法:")
    print("  • DQN (Deep Q-Network): 深度Q网络")
    print("  • PPO (Proximal Policy Optimization): 近端策略优化")
    print("\n🎮 游戏环境:")
    print("  • 支持8个世界，每个世界4个关卡")
    print("  • 图像预处理：灰度化、缩放、归一化")
    print("  • 帧堆叠：4帧连续观察")
    print("\n📁 项目结构:")
    print("  • mario_env.py: 游戏环境封装")
    print("  • dqn_agent.py: DQN智能体实现")
    print("  • ppo_agent.py: PPO智能体实现")
    print("  • train.py: 训练脚本")
    print("  • test.py: 测试脚本")
    print("  • utils.py: 工具函数")
    print("  • demo.py: 演示脚本")
    print("\n🚀 快速开始:")
    print("  1. 安装依赖: pip install -r requirements.txt")
    print("  2. 运行演示: python demo.py")
    print("  3. 开始训练: python train.py --algorithm dqn --episodes 1000")
    print("  4. 测试模型: python test.py --algorithm dqn --model_path models/dqn_mario.pth")
    print("\n💡 使用建议:")
    print("  • 首次使用建议先运行演示")
    print("  • 训练时建议关闭渲染以提高速度")
    print("  • 可以尝试不同的游戏关卡")
    print("  • 调整超参数以获得更好的性能")


def main():
    """主函数"""
    # 创建必要的目录
    create_models_directory()

    while True:
        try:
            print_banner()
            print_menu()

            choice = input("请选择功能 (1-8): ").strip()

            if choice == "1":
                run_demo()
            elif choice == "2":
                train_dqn()
            elif choice == "3":
                train_ppo()
            elif choice == "4":
                test_model()
            elif choice == "5":
                view_results()
            elif choice == "6":
                hyperparameter_tuning()
            elif choice == "7":
                show_help()
            elif choice == "8":
                print("\n👋 再见!")
                break
            else:
                print("❌ 无效选择，请输入1-8之间的数字")

            if choice != "8":
                input("\n按回车键继续...")

        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            input("按回车键继续...")


if __name__ == "__main__":
    main()
