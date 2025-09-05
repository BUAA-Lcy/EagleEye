# EagleEye - 足球场多目标轨迹追踪与可视化

## 项目简介

EagleEye是一个用于足球场上运动员多目标轨迹追踪和可视化的系统。该系统可以从侧面视角的足球比赛视频中检测和追踪运动员，并将其轨迹投影到足球场的俯视图上进行可视化。

主要功能包括：

- 足球运动员检测：使用计算机视觉技术检测视频中的足球运动员
- 多目标追踪：追踪每个运动员在视频中的运动轨迹
- 视角转换：将侧面视角的轨迹转换为俯视图
- 轨迹可视化：在足球场俯视图上可视化显示运动员的轨迹
- 双视图显示：同时显示原始视频和俯视图，便于对比分析

## 系统架构

项目由以下几个主要模块组成：

1. **检测模块**：负责检测视频中的足球运动员
2. **追踪模块**：负责追踪运动员的运动轨迹
3. **视频处理模块**：负责视频的读取和处理
4. **投影转换模块**：负责将侧面视角转换为俯视图
5. **可视化模块**：负责将原始视频和俯视图可视化显示

## 安装与配置

### 环境要求

- Python 3.8+
- OpenCV 4.5+
- PyTorch 1.9+
- ultralytics (YOLO模型支持)
- 其他依赖项（见requirements.txt）

### 推荐安装方式（conda环境）

1. 克隆仓库：

```bash
git clone https://github.com/yourusername/EagleEye.git
cd EagleEye
```

2. 创建并激活conda环境：

```bash
# 创建conda环境
conda create -n EagleEye python=3.8
conda activate EagleEye
```

3. 安装PyTorch（推荐使用conda安装以获得更好的GPU支持）：

```bash
# CPU版本
conda install pytorch torchvision torchaudio cpuonly -c pytorch

# GPU版本（CUDA 11.8）
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# GPU版本（CUDA 12.1）
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

4. 安装OpenCV：

```bash
conda install -c conda-forge opencv
```

5. 安装其他依赖项：

```bash
pip install ultralytics pillow scipy matplotlib seaborn pandas pyyaml tqdm
```

### 替代安装方式（pip）

如果不使用conda，也可以直接使用pip安装：

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
python -m src.main --video path/to/your/video.mp4
```

### 命令行参数

#### 基本参数
- `--video`：输入视频文件路径，如果不指定则使用摄像头
- `--model`：目标检测模型路径（可选）
- `--output`：输出视频文件路径（可选）
- `--start-time`：视频开始时间（分钟），默认为0
- `--duration`：处理视频时长（秒），默认为1秒

#### 模型配置参数
- `--model-size`：YOLO模型大小，可选值：n(最快), s(平衡), m(较高精度), l(高精度), x(最高精度)，默认为s
- `--model-version`：YOLO模型版本，可选值：v8, v10，默认为v10
- `--confidence`：检测置信度阈值（0.0-1.0），默认为0.15

#### 高级检测参数
- `--imgsz`：推理图像尺寸，默认1280（更大的尺寸可提高小目标检测）
- `--iou`：NMS IoU阈值，默认0.5（降低可减少重复检测）
- `--max-det`：每张图像的最大检测数量，默认300
- `--augment`：启用测试时数据增强（TTA），提高检测精度但降低速度
- `--agnostic-nms`：启用类别无关的NMS，可能提高多类别场景的检测效果

#### 处理模式参数
- `--batch-mode`：批处理模式，先处理完所有帧再输出视频
- `--lossless`：使用无损视频编码（文件会更大）
- `--debug`：启用调试模式，显示检测框和详细信息

### 使用流程

1. 运行程序后，系统会提示您在视频的第一帧上选择足球场的四个角点（按顺序：左上、右上、右下、左下）
2. 选择完角点后，系统会自动开始检测和追踪运动员
3. 左侧显示原始视频，右侧显示足球场俯视图和运动员轨迹
4. 按ESC键退出程序

## 使用示例

### 基本使用

```bash

# 使用视频文件
python -m src.main --video data/demo.mp4

# 使用自定义模型并保存输出视频
python -m src.main --video data/demo.mp4  --output output/result.mp4
```

### 高质量检测示例

```bash
# 使用大模型和高分辨率进行高精度检测
python -m src.main --video data/demo.mp4 --model-version v10 --model-size l --imgsz 1280 --confidence 0.1 --debug

# 批处理模式（推荐用于最终输出）
python -m src.main --video data/demo.mp4 --model-version v10 --output data/output/demo.mp4 --batch-mode --model-size l --confidence 0.3 --imgsz 1280

# 启用测试时增强以获得更好的检测效果
python -m src.main --video data/demo.mp4 --model-size x --augment --agnostic-nms --confidence 0.2
```

### 调试和开发示例

```bash
# 调试模式，显示所有检测框和信息
python -m src.main --video data/demo.mp4 --debug --confidence 0.1

# 从指定时间开始处理（30分钟处开始）
python -m src.main --video data/demo.mp4 --start-time 30 --duration 60

# 无损输出（用于后期处理）
python -m src.main --video data/demo.mp4 --output data/output/lossless.mp4 --lossless
```

## 项目结构

```
EagleEye/
├── data/                  # 数据目录
├── models/                # 模型目录
├── resources/             # 资源文件目录
├── src/                   # 源代码目录
│   ├── detection/         # 检测模块
│   │   ├── __init__.py
│   │   └── detector.py    # 运动员检测器
│   ├── tracking/          # 追踪模块
│   │   ├── __init__.py
│   │   └── tracker.py     # 运动员追踪器
│   ├── video/             # 视频处理模块
│   │   ├── __init__.py
│   │   └── video_processor.py  # 视频处理器
│   ├── projection/        # 投影转换模块
│   │   ├── __init__.py
│   │   └── homography.py  # 单应性变换
│   ├── visualization/     # 可视化模块
│   │   ├── __init__.py
│   │   └── visualizer.py  # 可视化器
│   ├── utils/             # 工具函数
│   │   └── __init__.py
│   ├── __init__.py
│   └── main.py            # 主程序入口
├── tests/                 # 测试目录
├── .gitignore
├── README.md
└── requirements.txt       # 依赖项
```

## 扩展与改进
- 更精细地判别帧之间的追踪（通过物理方法 速度 加速度等）
- 使用更先进的目标检测算法提高检测精度
- 使用更复杂的多目标追踪算法（如DeepSORT、ByteTrack等）提高追踪稳定性
- 添加球员身份识别功能，识别球员号码和角色
- 添加球员数据统计功能，如跑动距离、热力图等
- 优化单应性变换算法，提高投影精度
- 添加用户界面，方便操作和配置



## 联系方式

如有任何问题或建议，请联系：1417743380@qq.com


## 技术特性

### 核心功能
- **智能目标检测**：基于YOLOv8/v10的高精度运动员检测
- **多目标追踪**：基于距离匹配的稳定轨迹追踪算法
- **视角转换**：单应性变换实现侧面视角到俯视图的精确投影
- **实时可视化**：双视图同步显示，支持轨迹颜色区分
- **批处理模式**：先收集后输出，确保视频质量和帧率一致性

### 性能优化
- **多尺度检测**：支持1280px高分辨率推理，提升小目标检测
- **智能NMS**：可调节IoU阈值，减少重复检测
- **测试时增强**：TTA技术提升检测鲁棒性
- **GPU加速**：完整支持CUDA加速推理

### 输出质量
- **高质量编码**：支持无损视频输出
- **进度监控**：实时显示处理进度和统计信息
- **调试模式**：可视化检测框和置信度信息