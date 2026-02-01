/**
 * @file audio_model_data.h
 * @brief AudioNet 模型数据占位符
 *
 * 实际使用时，需要：
 * 1. 训练 AudioNet 模型
 * 2. 转换为 TFLite 格式并量化
 * 3. 使用 xxd -i 转换为 C 数组
 *
 * 模型规格：
 * - 输入: 1×16×10 mel 频谱图 (int8)
 * - 输出: 4 类 (SILENCE, NOISE, VOICE, OTHER)
 * - 参数量: ~996
 * - 大小: ~1.0KB (int8)
 */

#ifndef AUDIO_MODEL_DATA_H
#define AUDIO_MODEL_DATA_H

#include <stdint.h>

// 模型数据（占位符 - 实际部署时替换）
extern const unsigned char audio_model_tflite[];
extern const unsigned int audio_model_tflite_len;

/*
 * 模型架构:
 *
 * 输入: 1×16×10 (mel 频谱图)
 *     ↓
 * Conv2D 3×3, stride=1, pad=1 (1→16)
 *     ↓ ReLU6
 *     16×16×10
 *     ↓
 * DS-Conv 3×3, stride=2, pad=1 (16→32)
 *     ↓ ReLU6
 *     32×8×5
 *     ↓
 * Global Average Pooling
 *     ↓
 *     32
 *     ↓
 * Dense (32→4)
 *     ↓
 * Softmax
 *     ↓
 * 输出: 4 类概率
 */

/*
 * Mel 频谱计算参考：
 *
 * - 采样率: 16000 Hz
 * - 帧长: 25ms (400 samples)
 * - 帧移: 10ms (160 samples)
 * - FFT 大小: 512
 * - Mel 滤波器: 16 个
 * - 频率范围: 300-8000 Hz
 *
 * 10 帧 mel 频谱 = 1 秒音频
 */

/*
 * TensorFlow 模型定义参考：
 *
 * def create_audio_net():
 *     model = tf.keras.Sequential([
 *         tf.keras.layers.Input(shape=(16, 10, 1)),
 *
 *         # Conv1: 1→16
 *         tf.keras.layers.Conv2D(16, 3, strides=1, padding='same'),
 *         tf.keras.layers.ReLU(max_value=6),
 *
 *         # DS-Conv1: 16→32
 *         tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same'),
 *         tf.keras.layers.ReLU(max_value=6),
 *         tf.keras.layers.Conv2D(32, 1),
 *         tf.keras.layers.ReLU(max_value=6),
 *
 *         # Global Average Pooling
 *         tf.keras.layers.GlobalAveragePooling2D(),
 *
 *         # Dense: 32→4
 *         tf.keras.layers.Dense(4, activation='softmax')
 *     ])
 *
 *     return model
 */

#endif // AUDIO_MODEL_DATA_H
