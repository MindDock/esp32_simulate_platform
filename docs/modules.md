# 模块说明

## 1. 感知降级层 (perception/)

### vision.py - 视觉降级

模拟 ESP32-S3 + OV2640 摄像头的能力上限。

```python
from perception.vision import VisionDowngrader, DowngradedFrame

# 约束常量
FRAME_WIDTH = 160       # 像素
FRAME_HEIGHT = 120      # 像素
TARGET_FPS = 5          # 帧率

# 使用
with VisionDowngrader() as vision:
    frame = vision.read_frame()
    # frame.data: np.ndarray (120, 160) uint8 灰度
    # frame.timestamp: float
    # frame.frame_id: int
```

**ESP32 对应**：OV2640 配置为 QQVGA (160×120) + Y8 灰度格式

**内存占用**：19,200 字节/帧

---

### audio.py - 音频降级

模拟 ESP32-S3 + I2S 数字麦克风（如 INMP441）。

```python
from perception.audio import AudioDowngrader, AudioChunk

# 约束常量
SAMPLE_RATE = 16000     # Hz
CHUNK_SAMPLES = 1600    # 样本/块 (100ms)
CHANNELS = 1            # 单声道

# 使用
with AudioDowngrader(use_simulation=True) as audio:
    chunk = audio.read_chunk(timeout=0.1)
    # chunk.data: np.ndarray (1600,) int16
    # chunk.timestamp: float
    # chunk.chunk_id: int
```

**ESP32 对应**：I2S 外设 + DMA 传输

**内存占用**：3,200 字节/块

---

## 2. 推理层 (inference/)

### motion_detector.py - 帧差法运动检测

最基础的运动检测，ESP32 上最常用。

```python
from inference.motion_detector import MotionDetector, MotionResult

detector = MotionDetector()
result = detector.detect(frame)

# result.has_motion: bool
# result.motion_ratio: float (0.0-1.0) 变化像素占比
# result.motion_intensity: float (0.0-1.0) 平均变化强度
# result.inference_time_ms: float
```

**算法**：
1. 计算当前帧与上一帧的绝对差
2. 差值超过阈值(25)的像素计为运动像素
3. 运动像素占比超过 2% 判定为有运动

**内存占用**：19,200 字节（存储上一帧）

---

### audio_analyzer.py - 音频能量分析

基于 FFT 的简单音频特征提取。

```python
from inference.audio_analyzer import AudioAnalyzer, AudioResult

analyzer = AudioAnalyzer()
result = analyzer.analyze(chunk)

# result.features.rms: float 能量
# result.features.low_energy: float 低频能量
# result.features.mid_energy: float 中频能量
# result.features.high_energy: float 高频能量
# result.is_silence: bool
# result.is_voice_like: bool
```

**算法**：
1. 256 点 FFT
2. 计算 3 频段能量（低/中/高）
3. 中频占比 > 40% 且过零率适中 → 人声

**内存占用**：~2KB（FFT 工作区）

---

### motion_classifier.py - CNN 运动分类

使用 Tiny CNN 区分运动类型。

```python
from inference.motion_classifier import MotionClassifier, MotionType

classifier = MotionClassifier()
result = classifier.classify(frame)

# result.motion_type: MotionType (NO_MOTION / SMALL_MOTION / LARGE_MOTION)
# result.confidence: float (0.0-1.0)
# result.probabilities: np.ndarray (3,)
```

**模型**：MotionNet
- 输入：32×24 灰度帧差图
- 架构：Conv → DS-Conv × 2 → GAP → Dense
- 参数：~1.1K
- 输出：3 类

---

### audio_classifier.py - CNN 音频分类

使用 Tiny CNN 区分声音类型。

```python
from inference.audio_classifier import AudioClassifier, AudioType

classifier = AudioClassifier()
result = classifier.classify(chunk)  # 返回 None 直到缓冲满

# result.audio_type: AudioType (SILENCE / NOISE / VOICE / OTHER)
# result.confidence: float (0.0-1.0)
# result.probabilities: np.ndarray (4,)
```

**模型**：AudioNet
- 输入：16 mel × 10 帧
- 架构：Conv → DS-Conv → GAP → Dense
- 参数：~1.0K
- 输出：4 类

---

## 3. 模型层 (models/)

### tiny_cnn.py - Tiny CNN 框架

纯 NumPy 实现的轻量级 CNN 推理框架。

```python
from models.tiny_cnn import (
    TinyCNN, DSConvBlock,
    DepthwiseConv2DParams, PointwiseConv2DParams,
    conv2d, relu6, global_avg_pool, dense, softmax
)

# 深度可分离卷积块
block = DSConvBlock(dw_params, pw_params)
output = block.forward(input)

# 参数量节省
# 标准 3×3 卷积 (16→32): 16×32×3×3 = 4,608
# DS 卷积 (16→32):       16×3×3 + 16×32 = 656
# 节省: 86%
```

---

## 4. 事件层 (events/)

### event_bus.py - 事件生成器

将连续信号转换为离散事件。

```python
from events.event_bus import EventGenerator, Event, EventType

generator = EventGenerator()

# 添加监听器
generator.add_listener(lambda event: print(event))

# 处理传感器数据
generator.process_motion(has_motion=True, intensity=0.5)
generator.process_audio(is_sound=True, is_voice_like=True)
generator.process_motion_class(motion_type=2, confidence=0.8)
generator.process_audio_class(audio_type=2, confidence=0.7)

# 检查空闲
generator.check_idle()
```

**事件类型**：

| 事件 | 来源 | 说明 |
|------|------|------|
| MOTION_STARTED | 帧差法 | 运动开始 |
| MOTION_STOPPED | 帧差法 | 运动停止 |
| SMALL_MOTION | CNN | 小幅运动 |
| LARGE_MOTION | CNN | 大幅运动 |
| SOUND_DETECTED | 能量分析 | 检测到声音 |
| VOICE_DETECTED | 能量分析 | 检测到人声 |
| SILENCE_DETECTED | 能量分析 | 安静了 |
| VOICE_CLASSIFIED | CNN | 确认人声 |
| SYSTEM_IDLE | 计时器 | 长时间无事件 |

---

## 5. 状态机层 (fsm/)

### state_machine.py - 情绪状态机

管理宠物的情绪状态和行为输出。

```python
from fsm.state_machine import PetStateMachine, PetState, StateOutput

fsm = PetStateMachine()

# 处理事件
output = fsm.process_event(event)
if output:
    print(output.expression)  # 表情
    print(output.led_color)   # LED 颜色
    print(output.sound)       # 声音文件

# 周期更新
output = fsm.update()

# 获取当前状态
print(fsm.state.name)
print(fsm.get_current_output())
```

详见 [状态机设计](./state-machine.md)
