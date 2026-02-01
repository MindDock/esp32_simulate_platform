# Seedling - ESP32-S3 AI 宠物原型

> 模拟 ESP32-S3 在 100 元级硬件上的真实能力边界，验证低成本 AI 宠物的可行性

## 项目目标

**不是追求效果最好，而是严格模拟 ESP32-S3 的真实能力边界。**

这是一个完整的 ESP32-S3 仿真平台，用于：
- 在 PC 上验证算法可行性
- 测试硬件约束下的性能极限
- 生成可直接移植的 C 代码模板

## 快速开始

```bash
# 安装依赖
pip install numpy opencv-python

# 运行（完整模式）
python main.py

# 禁用 CNN 分类
python main.py --no-cnn

# 禁用音频
python main.py --no-audio

# 运行性能测试
python -m tests.benchmark

# 运行压力测试
python -m tests.benchmark --stress --duration 30
```

## 硬件约束模拟

| 约束项 | ESP32-S3 限制 | 原型实现 |
|--------|---------------|----------|
| 视觉分辨率 | 160×120 灰度 | ✅ 强制降级 |
| 视觉帧率 | ≤5 FPS | ✅ 200ms 间隔 |
| 音频采样率 | 16kHz 单声道 | ✅ 模拟/真实 |
| 单块时长 | 100ms | ✅ 1600 样本 |
| 模型大小 | ≤60KB | ✅ ~8KB |
| 推理延迟 | ≥20ms | ✅ sleep 模拟 |
| SRAM | 512KB | ✅ ~50KB 使用 |

## 文档索引

### 设计文档
- [系统架构](./architecture.md) - 整体设计和数据流
- [模块说明](./modules.md) - 各模块详细说明
- [状态机设计](./state-machine.md) - 情绪状态转换规则
- [Tiny CNN](./tiny-cnn.md) - 轻量级神经网络设计

### 部署文档
- [部署指南](./deployment.md) - ESP32-S3 硬件部署概览
- [外设驱动](./esp32-peripherals.md) - GPIO/I2C/I2S/SPI 详解
- [FreeRTOS 任务](./freertos-tasks.md) - 双核任务设计

## 项目结构

```
seedling/
├── main.py                     # 主入口
├── requirements.txt            # Python 依赖
│
├── docs/                       # 文档
│   ├── README.md              # 本文件
│   ├── architecture.md        # 系统架构
│   ├── modules.md             # 模块说明
│   ├── state-machine.md       # 状态机设计
│   ├── tiny-cnn.md            # CNN 设计
│   ├── deployment.md          # 部署指南
│   ├── esp32-peripherals.md   # 外设驱动详解
│   └── freertos-tasks.md      # FreeRTOS 任务设计
│
├── perception/                 # 感知降级层
│   ├── vision.py              # 视觉（160×120 灰度）
│   └── audio.py               # 音频（16kHz 单声道）
│
├── inference/                  # 推理层
│   ├── motion_detector.py     # 帧差法运动检测
│   ├── audio_analyzer.py      # 音频能量分析
│   ├── motion_classifier.py   # CNN 运动分类
│   └── audio_classifier.py    # CNN 音频分类
│
├── models/                     # 模型定义
│   └── tiny_cnn.py            # Tiny CNN 框架
│
├── events/                     # 事件系统
│   └── event_bus.py           # 事件生成 + 防抖
│
├── fsm/                        # 状态机
│   └── state_machine.py       # 情绪状态管理
│
├── simulator/                  # 硬件约束模拟器
│   └── constraints.py         # ESP32-S3 限制模拟
│
├── tests/                      # 测试套件
│   └── benchmark.py           # 极限性能测试
│
└── esp32_template/             # ESP32-S3 C 代码模板
    ├── CMakeLists.txt         # 项目配置
    ├── sdkconfig.defaults     # SDK 默认配置
    ├── partitions.csv         # 分区表
    ├── main/                   # 主代码
    │   ├── main.c             # 入口
    │   ├── camera_driver.*    # 摄像头驱动
    │   ├── audio_driver.*     # 麦克风驱动
    │   ├── motion_detector.*  # 帧差法检测
    │   ├── audio_analyzer.*   # 音频分析
    │   ├── tflite_inference.* # TFLite 推理
    │   ├── event_queue.*      # 事件队列
    │   ├── pet_fsm.*          # 状态机
    │   ├── display_driver.*   # OLED 显示
    │   └── audio_output.*     # 喇叭输出
    └── models/                 # 模型头文件
        ├── motion_model_data.h
        └── audio_model_data.h
```

## 模拟器功能

### 硬件约束检查

```python
from simulator.constraints import ESP32S3, MemoryType

# 启用严格模式
ESP32S3.enable_strict_mode()

# 分配内存（会检查是否超限）
ESP32S3.allocate_memory("frame_buffer", 19200, MemoryType.SRAM)

# 检查模型大小
ESP32S3.check_model_size(50 * 1024, "motion_net")

# 模拟延迟
ESP32S3.simulate_delay('cnn_inference_small')

# 打印内存报告
print(ESP32S3.get_memory_report())
```

### 性能测试

```bash
# 完整测试
python -m tests.benchmark

# 指定测试类型
python -m tests.benchmark --test model
python -m tests.benchmark --test inference
python -m tests.benchmark --test memory

# 压力测试
python -m tests.benchmark --stress --duration 60
```

## 内存使用

```
ESP32-S3 SRAM 使用（约 50KB / 512KB = 10%）

视觉帧缓冲 ×2      38,400 B   当前帧 + 上一帧
运动检测工作区      1,024 B   临时变量
音频块缓冲          3,200 B   100ms @ 16kHz
FFT 工作区          1,536 B   complex + 频谱
mel 滤波器组        8,256 B   预计算
mel 帧缓冲            640 B   10 帧特征
CNN 工作区          3,840 B   视觉 + 音频
事件+状态机           768 B   防抖器 + 状态
────────────────────────────
总计               ~58 KB
```

## 模型规格

| 模型 | 输入 | 输出 | 参数量 | float32 | int8 |
|------|------|------|--------|---------|------|
| MotionNet | 32×24 灰度 | 3 类 | 1,107 | 4.3KB | 1.1KB |
| AudioNet | 16×10 mel | 4 类 | 996 | 3.9KB | 1.0KB |
| **合计** | | | **2,103** | **8.2KB** | **2.1KB** |

## 状态机

```
IDLE ──→ CURIOUS ──→ ALERT ──→ HAPPY
  │         │          ↑         ↑
  ├────→ LISTENING ────┴─────────┘
  │
  └──→ SLEEPY (10秒无事件)
```

## ESP32-S3 部署

1. 安装 ESP-IDF v5.1+
2. 复制 `esp32_template/` 到目标目录
3. 添加模型数据头文件
4. 编译烧录

```bash
cd esp32_template
idf.py set-target esp32s3
idf.py build
idf.py flash monitor
```

## 许可证

MIT License
