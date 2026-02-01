/**
 * @file audio_analyzer.h
 * @brief 音频能量分析
 */

#ifndef AUDIO_ANALYZER_H
#define AUDIO_ANALYZER_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

// 分析结果
typedef struct {
    float rms;              // 能量 (0-1)
    float low_energy;       // 低频能量
    float mid_energy;       // 中频能量
    float high_energy;      // 高频能量
    bool is_silence;        // 是否静音
    bool is_voice_like;     // 是否像人声
} audio_result_t;

/**
 * @brief 初始化音频分析器
 */
void audio_analyzer_init(void);

/**
 * @brief 分析音频块
 * @param buffer 音频数据
 * @param samples 样本数
 * @return 分析结果
 */
audio_result_t audio_analyze(const int16_t* buffer, size_t samples);

#endif // AUDIO_ANALYZER_H
