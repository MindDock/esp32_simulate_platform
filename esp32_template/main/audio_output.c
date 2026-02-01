/**
 * @file audio_output.c
 * @brief 音频输出驱动实现
 */

#include "audio_output.h"
#include "driver/i2s_std.h"
#include "esp_log.h"

static const char* TAG = "audio_out";

// 引脚定义
#define I2S_SPK_BCLK    45
#define I2S_SPK_LRC     46
#define I2S_SPK_DIN     47

static i2s_chan_handle_t tx_handle = NULL;

esp_err_t audio_output_init(void) {
    // 创建 I2S 通道
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(
        I2S_NUM_1, I2S_ROLE_MASTER
    );
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, &tx_handle, NULL));

    // 标准模式配置
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_16BIT,
            I2S_SLOT_MODE_MONO
        ),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_SPK_BCLK,
            .ws = I2S_SPK_LRC,
            .dout = I2S_SPK_DIN,
            .din = I2S_GPIO_UNUSED,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(tx_handle, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(tx_handle));

    ESP_LOGI(TAG, "Audio output initialized");
    return ESP_OK;
}

esp_err_t audio_play(const int16_t* data, size_t samples) {
    if (!tx_handle) return ESP_ERR_INVALID_STATE;

    size_t bytes_written = 0;

    return i2s_channel_write(
        tx_handle,
        data,
        samples * sizeof(int16_t),
        &bytes_written,
        portMAX_DELAY
    );
}

// 简单的蜂鸣音生成
static void generate_beep(int16_t* buffer, size_t samples, int freq) {
    for (size_t i = 0; i < samples; i++) {
        float t = (float)i / 16000.0f;
        float amplitude = 8000.0f;

        // 简单的衰减正弦波
        float decay = 1.0f - (float)i / samples;
        buffer[i] = (int16_t)(amplitude * decay * sinf(2 * 3.14159f * freq * t));
    }
}

void audio_play_state_sound(pet_state_t state) {
    static int16_t sound_buffer[3200];  // 200ms

    int freq;
    switch (state) {
        case STATE_CURIOUS:
            freq = 880;   // A5
            break;
        case STATE_LISTENING:
            freq = 660;   // E5
            break;
        case STATE_ALERT:
            freq = 1047;  // C6
            break;
        case STATE_HAPPY:
            freq = 1175;  // D6
            break;
        case STATE_SLEEPY:
            freq = 440;   // A4
            break;
        default:
            return;  // IDLE 不播放声音
    }

    generate_beep(sound_buffer, 3200, freq);
    audio_play(sound_buffer, 3200);
}
