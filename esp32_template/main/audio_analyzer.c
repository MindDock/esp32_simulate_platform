/**
 * @file audio_analyzer.c
 * @brief 音频能量分析实现
 */

#include "audio_analyzer.h"
#include "esp_dsp.h"
#include <math.h>
#include <string.h>

// 配置
#define FFT_SIZE        256
#define SILENCE_THRESH  0.01f
#define VOICE_MID_RATIO 0.4f

// FFT 缓冲
static float fft_input[FFT_SIZE * 2];
static float fft_output[FFT_SIZE];

void audio_analyzer_init(void) {
    // 初始化 ESP-DSP FFT
    dsps_fft2r_init_fc32(NULL, FFT_SIZE);
}

audio_result_t audio_analyze(const int16_t* buffer, size_t samples) {
    audio_result_t result = {0};

    // 1. 计算 RMS
    int64_t sum_sq = 0;
    for (size_t i = 0; i < samples; i++) {
        sum_sq += (int64_t)buffer[i] * buffer[i];
    }
    result.rms = sqrtf((float)sum_sq / samples) / 32768.0f;
    result.is_silence = result.rms < SILENCE_THRESH;

    if (result.is_silence) {
        return result;
    }

    // 2. 准备 FFT 输入
    for (int i = 0; i < FFT_SIZE; i++) {
        if (i < samples) {
            fft_input[i * 2] = buffer[i] / 32768.0f;
        } else {
            fft_input[i * 2] = 0;
        }
        fft_input[i * 2 + 1] = 0;  // 虚部
    }

    // 3. 执行 FFT
    dsps_fft2r_fc32(fft_input, FFT_SIZE);
    dsps_bit_rev_fc32(fft_input, FFT_SIZE);

    // 4. 计算幅度谱
    for (int i = 0; i < FFT_SIZE / 2; i++) {
        float real = fft_input[i * 2];
        float imag = fft_input[i * 2 + 1];
        fft_output[i] = sqrtf(real * real + imag * imag);
    }

    // 5. 计算频段能量
    // 低频: 0-500Hz (bin 0-8)
    // 中频: 500-2000Hz (bin 8-32)
    // 高频: 2000-8000Hz (bin 32-128)
    float low_sum = 0, mid_sum = 0, high_sum = 0;

    for (int i = 0; i < 8; i++) low_sum += fft_output[i];
    for (int i = 8; i < 32; i++) mid_sum += fft_output[i];
    for (int i = 32; i < 128; i++) high_sum += fft_output[i];

    float total = low_sum + mid_sum + high_sum;
    if (total > 0) {
        result.low_energy = low_sum / total;
        result.mid_energy = mid_sum / total;
        result.high_energy = high_sum / total;
    }

    // 6. 人声检测（中频主导）
    result.is_voice_like = result.mid_energy > VOICE_MID_RATIO;

    return result;
}
