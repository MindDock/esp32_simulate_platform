/**
 * @file audio_driver.h
 * @brief I2S 麦克风驱动 (INMP441)
 */

#ifndef AUDIO_DRIVER_H
#define AUDIO_DRIVER_H

#include "esp_err.h"
#include <stdint.h>
#include <stddef.h>

// 音频配置
#define AUDIO_SAMPLE_RATE   16000
#define AUDIO_CHUNK_SAMPLES 1600    // 100ms

/**
 * @brief 初始化音频输入
 */
esp_err_t audio_init(void);

/**
 * @brief 读取音频数据
 * @param buffer 输出缓冲区
 * @param samples 期望样本数
 * @return 实际读取样本数
 */
size_t audio_read(int16_t* buffer, size_t samples);

#endif // AUDIO_DRIVER_H
