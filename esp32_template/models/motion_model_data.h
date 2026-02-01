/**
 * @file motion_model_data.h
 * @brief MotionNet 模型数据占位符
 *
 * 实际使用时，需要：
 * 1. 训练 MotionNet 模型
 * 2. 转换为 TFLite 格式并量化
 * 3. 使用 xxd -i 转换为 C 数组
 *
 * 模型规格：
 * - 输入: 1×32×24 灰度帧差图 (int8)
 * - 输出: 3 类 (NO_MOTION, SMALL_MOTION, LARGE_MOTION)
 * - 参数量: ~1,107
 * - 大小: ~1.1KB (int8)
 */

#ifndef MOTION_MODEL_DATA_H
#define MOTION_MODEL_DATA_H

#include <stdint.h>

// 模型数据（占位符 - 实际部署时替换）
// 使用 xxd -i motion_model.tflite > motion_model_data.h 生成
extern const unsigned char motion_model_tflite[];
extern const unsigned int motion_model_tflite_len;

/*
 * 模型架构:
 *
 * 输入: 1×32×24 (灰度帧差图)
 *     ↓
 * Conv2D 3×3, stride=2, pad=1 (1→8)
 *     ↓ ReLU6
 *     8×16×12
 *     ↓
 * DS-Conv 3×3, stride=2, pad=1 (8→16)
 *     ↓ ReLU6
 *     16×8×6
 *     ↓
 * DS-Conv 3×3, stride=2, pad=1 (16→32)
 *     ↓ ReLU6
 *     32×4×3
 *     ↓
 * Global Average Pooling
 *     ↓
 *     32
 *     ↓
 * Dense (32→3)
 *     ↓
 * Softmax
 *     ↓
 * 输出: 3 类概率
 */

/*
 * TensorFlow 模型定义参考：
 *
 * import tensorflow as tf
 *
 * def create_motion_net():
 *     model = tf.keras.Sequential([
 *         tf.keras.layers.Input(shape=(32, 24, 1)),
 *
 *         # Conv1: 1→8
 *         tf.keras.layers.Conv2D(8, 3, strides=2, padding='same'),
 *         tf.keras.layers.ReLU(max_value=6),
 *
 *         # DS-Conv1: 8→16
 *         tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same'),
 *         tf.keras.layers.ReLU(max_value=6),
 *         tf.keras.layers.Conv2D(16, 1),
 *         tf.keras.layers.ReLU(max_value=6),
 *
 *         # DS-Conv2: 16→32
 *         tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same'),
 *         tf.keras.layers.ReLU(max_value=6),
 *         tf.keras.layers.Conv2D(32, 1),
 *         tf.keras.layers.ReLU(max_value=6),
 *
 *         # Global Average Pooling
 *         tf.keras.layers.GlobalAveragePooling2D(),
 *
 *         # Dense: 32→3
 *         tf.keras.layers.Dense(3, activation='softmax')
 *     ])
 *
 *     return model
 */

#endif // MOTION_MODEL_DATA_H
