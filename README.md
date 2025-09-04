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

- Python 3.7+
- OpenCV 4.5+
- NumPy
- 其他依赖项（见requirements.txt）

### 安装步骤

1. 克隆仓库：

```bash
git clone https://github.com/yourusername/EagleEye.git
cd EagleEye
```

2. 创建并激活虚拟环境（可选）：

```bash
# 使用conda
conda create -n EagleEye python=3.8
conda activate EagleEye

# 或使用venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate  # Windows
```

3. 安装依赖项：

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
python -m src.main --video path/to/your/video.mp4
```

### 命令行参数

- `--video`：输入视频文件路径，如果不指定则使用摄像头
- `--model`：目标检测模型路径（可选）
- `--output`：输出视频文件路径（可选）

### 使用流程

1. 运行程序后，系统会提示您在视频的第一帧上选择足球场的四个角点（按顺序：左上、右上、右下、左下）
2. 选择完角点后，系统会自动开始检测和追踪运动员
3. 左侧显示原始视频，右侧显示足球场俯视图和运动员轨迹
4. 按ESC键退出程序

## 示例

```bash
# 使用摄像头
python -m src.main

# 使用视频文件
python -m src.main --video data/football_match.mp4

# 使用自定义模型并保存输出视频
python -m src.main --video data/football_match.mp4 --model models/yolov5s.pt --output output/result.avi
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

- 使用更先进的目标检测算法（如YOLOv5、Faster R-CNN等）提高检测精度
- 使用更复杂的多目标追踪算法（如DeepSORT、ByteTrack等）提高追踪稳定性
- 添加球员身份识别功能，识别球员号码和角色
- 添加球员数据统计功能，如跑动距离、热力图等
- 优化单应性变换算法，提高投影精度
- 添加用户界面，方便操作和配置

## 许可证

[MIT License](LICENSE)

## 联系方式

如有任何问题或建议，请联系：your.email@example.com