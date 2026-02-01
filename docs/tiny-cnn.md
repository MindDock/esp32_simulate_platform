# Tiny CNN 设计

## 设计约束

| 约束 | 限制值 | 说明 |
|------|--------|------|
| 模型总大小 | ≤ 60KB | float32 格式 |
| 量化后大小 | ≤ 15KB | int8 格式 |
| 单次推理延迟 | ≥ 20ms | ESP32-S3 @ 240MHz |
| 输入尺寸 | 尽量小 | 减少内存和计算 |
| 输出类别 | ≤ 10 | 简单分类任务 |

## 核心优化：深度可分离卷积

### 标准卷积 vs 深度可分离卷积

```
标准卷积 (Standard Conv):
  输入: C_in × H × W
  卷积核: C_out × C_in × K × K
  参数量: C_out × C_in × K × K

深度可分离卷积 (Depthwise Separable Conv):
  = 深度卷积 (Depthwise) + 逐点卷积 (Pointwise)

  深度卷积: C_in × 1 × K × K  (每通道独立卷积)
  逐点卷积: C_out × C_in × 1 × 1  (1×1 卷积混合通道)
  参数量: C_in × K × K + C_out × C_in
```

### 参数量对比

以 3×3 卷积，16→32 通道为例：

| 类型 | 参数量 | 比例 |
|------|--------|------|
| 标准卷积 | 16×32×3×3 = 4,608 | 100% |
| DS 卷积 | 16×3×3 + 32×16 = 656 | 14% |
| **节省** | | **86%** |

## MotionNet 架构

运动分类网络，区分静止/小动作/大动作。

```
输入: 1 × 32 × 24 (灰度帧差图)
    ↓
Conv2D 3×3, stride=2, pad=1 (1→8)
    ↓ ReLU6
    8 × 16 × 12
    ↓
DS-Conv 3×3, stride=2, pad=1 (8→16)
    ↓ ReLU6
    16 × 8 × 6
    ↓
DS-Conv 3×3, stride=2, pad=1 (16→32)
    ↓ ReLU6
    32 × 4 × 3
    ↓
Global Average Pooling
    ↓
    32
    ↓
Dense (32→3)
    ↓
Softmax
    ↓
输出: 3 类概率 [NO_MOTION, SMALL_MOTION, LARGE_MOTION]
```

**参数量统计**：

| 层 | 参数量 |
|----|--------|
| Conv1 (1→8) | 8×1×3×3 + 8 = 80 |
| DS-Conv1 (8→16) | 8×3×3 + 8 + 16×8 + 16 = 224 |
| DS-Conv2 (16→32) | 16×3×3 + 16 + 32×16 + 32 = 704 |
| Dense (32→3) | 32×3 + 3 = 99 |
| **总计** | **~1,107** |

**模型大小**：
- float32: 1,107 × 4 = 4.3 KB
- int8: 1,107 × 1 = 1.1 KB

## AudioNet 架构

音频分类网络，区分静音/噪音/人声/其他。

```
输入: 1 × 16 × 10 (mel 频谱图)
    ↓
Conv2D 3×3, stride=1, pad=1 (1→16)
    ↓ ReLU6
    16 × 16 × 10
    ↓
DS-Conv 3×3, stride=2, pad=1 (16→32)
    ↓ ReLU6
    32 × 8 × 5
    ↓
Global Average Pooling
    ↓
    32
    ↓
Dense (32→4)
    ↓
Softmax
    ↓
输出: 4 类概率 [SILENCE, NOISE, VOICE, OTHER]
```

**参数量统计**：

| 层 | 参数量 |
|----|--------|
| Conv1 (1→16) | 16×1×3×3 + 16 = 160 |
| DS-Conv1 (16→32) | 16×3×3 + 16 + 32×16 + 32 = 704 |
| Dense (32→4) | 32×4 + 4 = 132 |
| **总计** | **~996** |

**模型大小**：
- float32: 996 × 4 = 3.9 KB
- int8: 996 × 1 = 1.0 KB

## 激活函数

使用 ReLU6 而非 ReLU：

```python
def relu6(x):
    return np.clip(x, 0, 6)
```

**为什么用 ReLU6**：
- 输出有界 [0, 6]
- 量化更友好（范围固定）
- MobileNet 验证过的选择

## 量化策略

### 训练时量化感知 (QAT)

```python
# TensorFlow 示例
import tensorflow as tf

# 创建量化感知模型
quantize_model = tf.keras.Sequential([
    tf.keras.layers.experimental.preprocessing.Rescaling(1./255),
    # ... 模型层 ...
])

# 应用量化感知训练
import tensorflow_model_optimization as tfmot
qat_model = tfmot.quantization.keras.quantize_model(quantize_model)
```

### 后训练量化

```python
# TensorFlow Lite 转换
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()
```

## ESP32 部署

### TensorFlow Lite Micro

```c
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// 模型数据
extern const unsigned char motion_model_data[];
extern const unsigned int motion_model_data_len;

// 操作解析器（只注册需要的操作）
static tflite::MicroMutableOpResolver<6> resolver;
resolver.AddConv2D();
resolver.AddDepthwiseConv2D();
resolver.AddRelu6();
resolver.AddMean();      // Global Average Pool
resolver.AddFullyConnected();
resolver.AddSoftmax();

// 分配张量内存
constexpr int kTensorArenaSize = 10 * 1024;  // 10KB
uint8_t tensor_arena[kTensorArenaSize];

// 创建解释器
tflite::MicroInterpreter interpreter(
    model, resolver, tensor_arena, kTensorArenaSize);
interpreter.AllocateTensors();

// 推理
TfLiteTensor* input = interpreter.input(0);
// 填充输入数据...
interpreter.Invoke();
TfLiteTensor* output = interpreter.output(0);
```

### 模型转换为 C 数组

```bash
# 转换 .tflite 为 C 头文件
xxd -i motion_model.tflite > motion_model_data.h
```

```c
// motion_model_data.h
unsigned char motion_model_tflite[] = {
  0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, ...
};
unsigned int motion_model_tflite_len = 4328;
```

## 训练数据建议

### 运动分类数据

| 类别 | 样本数 | 采集场景 |
|------|--------|----------|
| NO_MOTION | 500+ | 静止场景，轻微光线变化 |
| SMALL_MOTION | 500+ | 手势、物体轻微移动 |
| LARGE_MOTION | 500+ | 人走动、靠近摄像头 |

### 音频分类数据

| 类别 | 样本数 | 采集场景 |
|------|--------|----------|
| SILENCE | 500+ | 安静房间 |
| NOISE | 500+ | 风扇、空调、环境噪音 |
| VOICE | 1000+ | 各种人声、距离、音量 |
| OTHER | 500+ | 音乐、动物叫声、铃声 |

## 性能优化

### 1. 使用 ESP32-S3 向量指令

```c
// ESP-DSP 库
#include "dsps_dotprod.h"

// 使用优化的点积运算
dsps_dotprode_f32(input, weights, &output, len);
```

### 2. 权重预加载

```c
// 模型权重放 Flash，推理时流式读取
// 避免一次性加载到 SRAM
```

### 3. 双缓冲输入

```c
// 采集和推理并行
// Buffer A: 正在采集
// Buffer B: 正在推理
```
