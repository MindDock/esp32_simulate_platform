/**
 * @file tflite_inference.h
 * @brief TensorFlow Lite Micro 推理接口
 */

#ifndef TFLITE_INFERENCE_H
#define TFLITE_INFERENCE_H

#include "esp_err.h"
#include <stdint.h>

// 运动分类
typedef enum {
    MOTION_CLASS_NONE = 0,
    MOTION_CLASS_SMALL = 1,
    MOTION_CLASS_LARGE = 2,
} motion_class_t;

// 音频分类
typedef enum {
    AUDIO_CLASS_SILENCE = 0,
    AUDIO_CLASS_NOISE = 1,
    AUDIO_CLASS_VOICE = 2,
    AUDIO_CLASS_OTHER = 3,
} audio_class_t;

/**
 * @brief 初始化 TFLite 运行时
 */
esp_err_t tflite_init(void);

/**
 * @brief 运动分类
 * @param frame 灰度帧数据
 * @param width 帧宽度
 * @param height 帧高度
 * @param out_class 输出类别
 * @param out_confidence 输出置信度
 */
esp_err_t tflite_classify_motion(
    const uint8_t* frame,
    int width,
    int height,
    int* out_class,
    float* out_confidence
);

/**
 * @brief 音频分类
 * @param out_class 输出类别
 * @param out_confidence 输出置信度
 */
esp_err_t tflite_classify_audio(
    int* out_class,
    float* out_confidence
);

/**
 * @brief 添加音频块到缓冲
 * @param chunk 音频数据
 * @param samples 样本数
 */
void tflite_add_audio_chunk(const int16_t* chunk, size_t samples);

#endif // TFLITE_INFERENCE_H
