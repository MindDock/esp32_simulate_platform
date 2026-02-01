/**
 * @file audio_driver.c
 * @brief I2S 麦克风驱动实现
 */

#include "audio_driver.h"
#include "driver/i2s_std.h"
#include "esp_log.h"

static const char* TAG = "audio_in";

// 引脚定义
#define I2S_MIC_SCK     42
#define I2S_MIC_WS      41
#define I2S_MIC_SD      2

static i2s_chan_handle_t rx_handle = NULL;

esp_err_t audio_init(void) {
    // 创建 I2S 通道
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(
        I2S_NUM_0, I2S_ROLE_MASTER
    );
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, NULL, &rx_handle));

    // 标准模式配置
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(AUDIO_SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_16BIT,
            I2S_SLOT_MODE_MONO
        ),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_MIC_SCK,
            .ws = I2S_MIC_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = I2S_MIC_SD,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_handle, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(rx_handle));

    ESP_LOGI(TAG, "Audio input initialized: %d Hz, %d samples/chunk",
        AUDIO_SAMPLE_RATE, AUDIO_CHUNK_SAMPLES);

    return ESP_OK;
}

size_t audio_read(int16_t* buffer, size_t samples) {
    size_t bytes_read = 0;

    esp_err_t ret = i2s_channel_read(
        rx_handle,
        buffer,
        samples * sizeof(int16_t),
        &bytes_read,
        portMAX_DELAY
    );

    if (ret != ESP_OK) {
        ESP_LOGW(TAG, "Audio read failed: %d", ret);
        return 0;
    }

    return bytes_read / sizeof(int16_t);
}
