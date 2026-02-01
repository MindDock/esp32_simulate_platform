/**
 * @file audio_output.h
 * @brief 音频输出驱动 (MAX98357 I2S DAC)
 */

#ifndef AUDIO_OUTPUT_H
#define AUDIO_OUTPUT_H

#include "esp_err.h"
#include "pet_fsm.h"

/**
 * @brief 初始化音频输出
 */
esp_err_t audio_output_init(void);

/**
 * @brief 播放状态对应的声音
 * @param state 当前状态
 */
void audio_play_state_sound(pet_state_t state);

/**
 * @brief 播放音频数据
 * @param data PCM 数据
 * @param samples 样本数
 */
esp_err_t audio_play(const int16_t* data, size_t samples);

#endif // AUDIO_OUTPUT_H
