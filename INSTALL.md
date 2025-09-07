# 安装说明

这个项目使用强化学习算法训练 AI 玩超级马里奥兄弟游戏。本文档将指导你完成安装和设置过程。

## 系统要求

### 操作系统

- **Windows 10/11** (推荐)
- **macOS 10.15+** (推荐)
- **Ubuntu 18.04+** (推荐)

### Python 版本

- **Python 3.8+** (推荐 Python 3.9 或 3.10)
- 不支持 Python 2.x

### 硬件要求

- **CPU**: 双核以上 (推荐四核)
- **内存**: 8GB 以上 (推荐 16GB)
- **GPU**: 可选，支持 CUDA 的 NVIDIA 显卡 (推荐 GTX 1060 或更高)
- **存储**: 至少 2GB 可用空间

## 安装步骤

### 1. 安装 Python

#### Windows

1. 访问 [Python 官网](https://www.python.org/downloads/)
2. 下载 Python 3.9 或 3.10 的最新版本
3. 运行安装程序，**确保勾选"Add Python to PATH"**
4. 验证安装：打开命令提示符，输入 `python --version`

#### macOS

1. 使用 Homebrew 安装 (推荐):
   ```bash
   brew install python@3.9
   ```
2. 或者从官网下载安装包
3. 验证安装：`python3 --version`

#### Ubuntu/Debian

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
```

### 2. 创建虚拟环境 (推荐)

```bash
# 创建虚拟环境
python -m venv mario_rl_env

# 激活虚拟环境
# Windows:
mario_rl_env\Scripts\activate
# macOS/Linux:
source mario_rl_env/bin/activate
```

### 3. 安装依赖

```bash
# 升级pip
pip install --upgrade pip

# 安装依赖包
pip install -r requirements.txt
```

### 4. 验证安装

```bash
# 测试Python包导入
python -c "import torch; import gym; import cv2; print('所有依赖安装成功!')"
```

## 常见问题解决

### 1. PyTorch 安装失败

#### 问题：CUDA 版本不匹配

**解决方案**：

1. 检查 NVIDIA 驱动版本：`nvidia-smi`
2. 访问 [PyTorch 官网](https://pytorch.org/get-started/locally/)
3. 选择正确的 CUDA 版本安装命令

#### 问题：内存不足

**解决方案**：

```bash
# 使用CPU版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 2. gym-super-mario-bros 安装失败

#### 问题：编译错误

**解决方案**：

```bash
# 安装编译工具
# Windows: 安装Visual Studio Build Tools
# macOS: 安装Xcode Command Line Tools
# Ubuntu: sudo apt install build-essential

# 重新安装
pip install --no-cache-dir gym-super-mario-bros
```

#### 问题：依赖缺失

**解决方案**：

```bash
# 安装系统依赖
# Ubuntu/Debian:
sudo apt install libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev

# macOS:
brew install sdl2 sdl2_image sdl2_mixer sdl2_ttf
```

### 3. OpenCV 安装失败

#### 问题：pip 安装失败

**解决方案**：

```bash
# 使用conda安装
conda install opencv-python

# 或者使用预编译包
pip install opencv-python-headless
```

### 4. 权限问题

#### 问题：pip 权限错误

**解决方案**：

```bash
# 使用用户安装
pip install --user -r requirements.txt

# 或者使用虚拟环境 (推荐)
```

## 环境配置

### 1. 设置环境变量

#### Windows

```cmd
set PYTHONPATH=%PYTHONPATH%;C:\path\to\your\project
```

#### macOS/Linux

```bash
export PYTHONPATH=$PYTHONPATH:/path/to/your/project
```

### 2. GPU 配置 (可选)

#### 检查 CUDA 支持

```python
import torch
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"当前GPU: {torch.cuda.get_device_name()}")
```

#### 设置 GPU 设备

```python
# 在代码中指定GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
```

### 3. 性能优化

#### 启用多进程

```python
# 在训练脚本中
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
```

#### 内存优化

```python
# 限制GPU内存使用
import torch
torch.cuda.empty_cache()
torch.cuda.set_per_process_memory_fraction(0.8)
```

## 测试安装

### 1. 运行演示

```bash
python demo.py
```

### 2. 测试环境

```bash
python -c "
from mario_env import create_mario_env
env = create_mario_env(world=1, stage=1)
print('环境创建成功!')
env.close()
"
```

### 3. 测试智能体

```bash
python -c "
from dqn_agent import DQNAgent
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
agent = DQNAgent((4, 84, 84), 7, device)
print('DQN智能体创建成功!')
"
```

## 故障排除

### 1. 检查依赖版本

```bash
pip list | grep -E "(torch|gym|opencv|numpy)"
```

### 2. 检查 Python 路径

```bash
python -c "import sys; print('\n'.join(sys.path))"
```

### 3. 检查 CUDA 安装

```bash
# Windows
nvcc --version

# macOS/Linux
nvidia-smi
```

### 4. 重新安装依赖

```bash
# 清理缓存
pip cache purge

# 重新安装
pip install --no-cache-dir -r requirements.txt
```

## 获取帮助

如果遇到问题，请：

1. 检查本文档的常见问题部分
2. 查看项目的 GitHub Issues
3. 在相关论坛寻求帮助
4. 联系项目维护者

## 更新日志

- **v1.0.0**: 初始版本，支持 DQN 和 PPO 算法
- **v1.1.0**: 添加环境包装器和工具函数
- **v1.2.0**: 改进训练脚本和测试功能

---

**注意**: 首次运行可能需要下载游戏 ROM 文件，请确保网络连接正常。
