# ESP32-S3 外设驱动指南

本文档详细说明 ESP32-S3 各外设的配置和驱动方法，为 Python 原型到 C 代码移植提供参考。

## 一、GPIO 基础

### 1.1 GPIO 配置

```c
#include "driver/gpio.h"

// 配置为输出
gpio_config_t io_conf = {
    .pin_bit_mask = (1ULL << GPIO_NUM_2),  // GPIO2
    .mode = GPIO_MODE_OUTPUT,
    .pull_up_en = GPIO_PULLUP_DISABLE,
    .pull_down_en = GPIO_PULLDOWN_DISABLE,
    .intr_type = GPIO_INTR_DISABLE,
};
gpio_config(&io_conf);

// 配置为输入（带中断）
io_conf.pin_bit_mask = (1ULL << GPIO_NUM_4);
io_conf.mode = GPIO_MODE_INPUT;
io_conf.pull_up_en = GPIO_PULLUP_ENABLE;
io_conf.intr_type = GPIO_INTR_NEGEDGE;  // 下降沿触发
gpio_config(&io_conf);

// GPIO 操作
gpio_set_level(GPIO_NUM_2, 1);       // 设置高电平
int level = gpio_get_level(GPIO_NUM_4);  // 读取电平
```

### 1.2 GPIO 中断

```c
// 安装 GPIO ISR 服务
gpio_install_isr_service(0);

// 添加中断处理函数
static void IRAM_ATTR gpio_isr_handler(void* arg) {
    uint32_t gpio_num = (uint32_t) arg;
    // 在 ISR 中发送事件到队列
    xQueueSendFromISR(gpio_evt_queue, &gpio_num, NULL);
}

gpio_isr_handler_add(GPIO_NUM_4, gpio_isr_handler, (void*) GPIO_NUM_4);
```

## 二、摄像头 (OV2640)

### 2.1 引脚定义

```c
#define CAM_PIN_PWDN    -1      // 未使用
#define CAM_PIN_RESET   -1      // 未使用
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD    4       // I2C SDA
#define CAM_PIN_SIOC    5       // I2C SCL

#define CAM_PIN_D7      16
#define CAM_PIN_D6      17
#define CAM_PIN_D5      18
#define CAM_PIN_D4      12
#define CAM_PIN_D3      10
#define CAM_PIN_D2      8
#define CAM_PIN_D1      9
#define CAM_PIN_D0      11

#define CAM_PIN_VSYNC   6
#define CAM_PIN_HREF    7
#define CAM_PIN_PCLK    13
```

### 2.2 摄像头初始化

```c
#include "esp_camera.h"

static camera_config_t camera_config = {
    .pin_pwdn = CAM_PIN_PWDN,
    .pin_reset = CAM_PIN_RESET,
    .pin_xclk = CAM_PIN_XCLK,
    .pin_sccb_sda = CAM_PIN_SIOD,
    .pin_sccb_scl = CAM_PIN_SIOC,

    .pin_d7 = CAM_PIN_D7,
    .pin_d6 = CAM_PIN_D6,
    .pin_d5 = CAM_PIN_D5,
    .pin_d4 = CAM_PIN_D4,
    .pin_d3 = CAM_PIN_D3,
    .pin_d2 = CAM_PIN_D2,
    .pin_d1 = CAM_PIN_D1,
    .pin_d0 = CAM_PIN_D0,

    .pin_vsync = CAM_PIN_VSYNC,
    .pin_href = CAM_PIN_HREF,
    .pin_pclk = CAM_PIN_PCLK,

    // XCLK 20MHz
    .xclk_freq_hz = 20000000,

    // 重要：使用灰度格式减少内存和处理量
    .pixel_format = PIXFORMAT_GRAYSCALE,

    // QQVGA = 160x120
    .frame_size = FRAMESIZE_QQVGA,

    // 不使用 JPEG
    .jpeg_quality = 12,

    // 双缓冲
    .fb_count = 2,

    // 帧缓冲放 PSRAM
    .fb_location = CAMERA_FB_IN_PSRAM,

    // 获取最新帧（丢弃旧帧）
    .grab_mode = CAMERA_GRAB_LATEST,
};

esp_err_t camera_init(void) {
    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera init failed: 0x%x", err);
        return err;
    }

    // 可选：调整传感器设置
    sensor_t *s = esp_camera_sensor_get();
    s->set_brightness(s, 0);     // -2 到 2
    s->set_contrast(s, 0);       // -2 到 2
    s->set_saturation(s, 0);     // -2 到 2
    s->set_gainceiling(s, GAINCEILING_2X);
    s->set_whitebal(s, 1);       // 自动白平衡
    s->set_exposure_ctrl(s, 1);  // 自动曝光

    return ESP_OK;
}
```

### 2.3 帧捕获

```c
camera_fb_t* camera_capture(void) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ESP_LOGE(TAG, "Camera capture failed");
        return NULL;
    }

    // fb->buf: 图像数据
    // fb->len: 数据长度 (160*120 = 19200 for grayscale)
    // fb->width: 160
    // fb->height: 120
    // fb->format: PIXFORMAT_GRAYSCALE

    return fb;
}

void camera_release(camera_fb_t* fb) {
    esp_camera_fb_return(fb);
}
```

### 2.4 帧差法实现

```c
static uint8_t prev_frame[160 * 120];
static bool has_prev_frame = false;

typedef struct {
    bool has_motion;
    float motion_ratio;
    float motion_intensity;
} motion_result_t;

motion_result_t detect_motion(camera_fb_t* fb) {
    motion_result_t result = {false, 0.0f, 0.0f};

    if (!has_prev_frame) {
        memcpy(prev_frame, fb->buf, fb->len);
        has_prev_frame = true;
        return result;
    }

    int motion_pixels = 0;
    int total_diff = 0;
    const int threshold = 25;

    for (int i = 0; i < fb->len; i++) {
        int diff = abs((int)fb->buf[i] - (int)prev_frame[i]);
        if (diff > threshold) {
            motion_pixels++;
            total_diff += diff;
        }
    }

    // 更新上一帧
    memcpy(prev_frame, fb->buf, fb->len);

    // 计算结果
    result.motion_ratio = (float)motion_pixels / fb->len;
    result.motion_intensity = motion_pixels > 0 ?
        (float)total_diff / motion_pixels / 255.0f : 0.0f;
    result.has_motion = result.motion_ratio > 0.02f;  // 2% 阈值

    return result;
}
```

## 三、I2S 麦克风 (INMP441)

### 3.1 引脚定义

```c
#define I2S_MIC_SCK     42      // 串行时钟
#define I2S_MIC_WS      41      // 字选择（LRCLK）
#define I2S_MIC_SD      2       // 串行数据输入
```

### 3.2 I2S 初始化

```c
#include "driver/i2s_std.h"

#define SAMPLE_RATE     16000
#define CHUNK_SAMPLES   1600    // 100ms

static i2s_chan_handle_t rx_handle;

esp_err_t audio_init(void) {
    // 创建 I2S 通道
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(
        I2S_NUM_0, I2S_ROLE_MASTER
    );
    i2s_new_channel(&chan_cfg, NULL, &rx_handle);

    // 标准模式配置
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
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

    i2s_channel_init_std_mode(rx_handle, &std_cfg);
    i2s_channel_enable(rx_handle);

    return ESP_OK;
}
```

### 3.3 音频读取

```c
static int16_t audio_buffer[CHUNK_SAMPLES];

size_t audio_read(int16_t* buffer, size_t samples) {
    size_t bytes_read = 0;

    i2s_channel_read(
        rx_handle,
        buffer,
        samples * sizeof(int16_t),
        &bytes_read,
        portMAX_DELAY
    );

    return bytes_read / sizeof(int16_t);
}

// 使用示例
void audio_task(void* arg) {
    while (1) {
        size_t read = audio_read(audio_buffer, CHUNK_SAMPLES);
        if (read == CHUNK_SAMPLES) {
            // 处理音频数据
            process_audio(audio_buffer, read);
        }
    }
}
```

### 3.4 简单能量检测

```c
typedef struct {
    float rms;
    bool is_silence;
} audio_result_t;

audio_result_t analyze_audio(int16_t* buffer, size_t samples) {
    audio_result_t result = {0.0f, true};

    // 计算 RMS
    int64_t sum_sq = 0;
    for (int i = 0; i < samples; i++) {
        sum_sq += (int64_t)buffer[i] * buffer[i];
    }
    result.rms = sqrtf((float)sum_sq / samples) / 32768.0f;

    // 判断静音
    result.is_silence = result.rms < 0.01f;

    return result;
}
```

## 四、I2S DAC (MAX98357)

### 4.1 引脚定义

```c
#define I2S_SPK_BCLK    45      // 位时钟
#define I2S_SPK_LRC     46      // 左右声道选择
#define I2S_SPK_DIN     47      // 数据输出
```

### 4.2 DAC 初始化

```c
static i2s_chan_handle_t tx_handle;

esp_err_t speaker_init(void) {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(
        I2S_NUM_1, I2S_ROLE_MASTER
    );
    i2s_new_channel(&chan_cfg, &tx_handle, NULL);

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
        },
    };

    i2s_channel_init_std_mode(tx_handle, &std_cfg);
    i2s_channel_enable(tx_handle);

    return ESP_OK;
}
```

### 4.3 播放音频

```c
esp_err_t speaker_play(const int16_t* data, size_t samples) {
    size_t bytes_written = 0;

    return i2s_channel_write(
        tx_handle,
        data,
        samples * sizeof(int16_t),
        &bytes_written,
        portMAX_DELAY
    );
}

// 播放存储在 Flash 中的音频
// 音频数据需要预先转换为 16kHz 16bit PCM
extern const int16_t chirp_wav[];
extern const size_t chirp_wav_len;

void play_chirp(void) {
    speaker_play(chirp_wav, chirp_wav_len);
}
```

## 五、OLED 显示 (SSD1306)

### 5.1 引脚定义

```c
#define OLED_SDA    38
#define OLED_SCL    39
#define OLED_ADDR   0x3C    // I2C 地址
```

### 5.2 I2C 初始化

```c
#include "driver/i2c.h"

esp_err_t i2c_master_init(void) {
    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = OLED_SDA,
        .scl_io_num = OLED_SCL,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = 400000,  // 400kHz
    };

    i2c_param_config(I2C_NUM_0, &conf);
    return i2c_driver_install(I2C_NUM_0, conf.mode, 0, 0, 0);
}
```

### 5.3 SSD1306 驱动

```c
// SSD1306 命令
#define SSD1306_CMD_DISPLAY_OFF     0xAE
#define SSD1306_CMD_DISPLAY_ON      0xAF
#define SSD1306_CMD_SET_CONTRAST    0x81
#define SSD1306_CMD_NORMAL_DISPLAY  0xA6
#define SSD1306_CMD_INVERT_DISPLAY  0xA7

// 发送命令
esp_err_t ssd1306_write_cmd(uint8_t cmd) {
    i2c_cmd_handle_t link = i2c_cmd_link_create();
    i2c_master_start(link);
    i2c_master_write_byte(link, (OLED_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(link, 0x00, true);  // 命令模式
    i2c_master_write_byte(link, cmd, true);
    i2c_master_stop(link);
    esp_err_t ret = i2c_master_cmd_begin(I2C_NUM_0, link, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(link);
    return ret;
}

// 发送数据
esp_err_t ssd1306_write_data(uint8_t* data, size_t len) {
    i2c_cmd_handle_t link = i2c_cmd_link_create();
    i2c_master_start(link);
    i2c_master_write_byte(link, (OLED_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(link, 0x40, true);  // 数据模式
    i2c_master_write(link, data, len, true);
    i2c_master_stop(link);
    esp_err_t ret = i2c_master_cmd_begin(I2C_NUM_0, link, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(link);
    return ret;
}

// 帧缓冲（128x64 / 8 = 1024 字节）
static uint8_t frame_buffer[1024];

void oled_clear(void) {
    memset(frame_buffer, 0, sizeof(frame_buffer));
}

void oled_set_pixel(int x, int y, bool on) {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;

    int page = y / 8;
    int bit = y % 8;
    int idx = page * 128 + x;

    if (on) {
        frame_buffer[idx] |= (1 << bit);
    } else {
        frame_buffer[idx] &= ~(1 << bit);
    }
}

void oled_update(void) {
    // 设置地址范围
    ssd1306_write_cmd(0x21);  // 列地址
    ssd1306_write_cmd(0);     // 起始
    ssd1306_write_cmd(127);   // 结束
    ssd1306_write_cmd(0x22);  // 页地址
    ssd1306_write_cmd(0);
    ssd1306_write_cmd(7);

    // 发送帧缓冲
    ssd1306_write_data(frame_buffer, sizeof(frame_buffer));
}
```

### 5.4 显示表情

```c
// 预定义表情（8x8 位图）
static const uint8_t FACE_IDLE[] = {
    0x3C, 0x42, 0xA5, 0x81, 0xA5, 0x99, 0x42, 0x3C  // (-_-)
};

static const uint8_t FACE_CURIOUS[] = {
    0x3C, 0x42, 0xA5, 0x81, 0xBD, 0x81, 0x42, 0x3C  // (O_O)
};

static const uint8_t FACE_HAPPY[] = {
    0x3C, 0x42, 0xA5, 0x81, 0x99, 0xA5, 0x42, 0x3C  // (^_^)
};

void draw_face(const uint8_t* face, int x, int y) {
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            bool on = (face[i] >> (7 - j)) & 1;
            oled_set_pixel(x + j, y + i, on);
        }
    }
}

// 显示状态表情
void show_expression(pet_state_t state) {
    oled_clear();

    const uint8_t* face;
    switch (state) {
        case STATE_CURIOUS:
            face = FACE_CURIOUS;
            break;
        case STATE_HAPPY:
            face = FACE_HAPPY;
            break;
        default:
            face = FACE_IDLE;
    }

    // 居中显示放大的表情 (32x32)
    for (int scale = 0; scale < 4; scale++) {
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                bool on = (face[i] >> (7 - j)) & 1;
                // 放大 4 倍
                for (int dy = 0; dy < 4; dy++) {
                    for (int dx = 0; dx < 4; dx++) {
                        oled_set_pixel(
                            48 + j * 4 + dx,
                            16 + i * 4 + dy,
                            on
                        );
                    }
                }
            }
        }
    }

    oled_update();
}
```

## 六、ADC (电池监测)

### 6.1 ADC 配置

```c
#include "esp_adc/adc_oneshot.h"

#define VBAT_ADC_CHANNEL    ADC_CHANNEL_0   // GPIO1

static adc_oneshot_unit_handle_t adc_handle;

esp_err_t battery_init(void) {
    adc_oneshot_unit_init_cfg_t init_cfg = {
        .unit_id = ADC_UNIT_1,
    };
    adc_oneshot_new_unit(&init_cfg, &adc_handle);

    adc_oneshot_chan_cfg_t chan_cfg = {
        .bitwidth = ADC_BITWIDTH_12,
        .atten = ADC_ATTEN_DB_11,  // 0-3.3V 范围
    };
    adc_oneshot_config_channel(adc_handle, VBAT_ADC_CHANNEL, &chan_cfg);

    return ESP_OK;
}
```

### 6.2 电压读取

```c
// 假设使用分压电阻 (100K + 100K)
#define VOLTAGE_DIVIDER_RATIO   2.0f
#define ADC_VREF                3.3f

float battery_read_voltage(void) {
    int raw;
    adc_oneshot_read(adc_handle, VBAT_ADC_CHANNEL, &raw);

    // 转换为电压
    float adc_voltage = (float)raw / 4095.0f * ADC_VREF;
    float battery_voltage = adc_voltage * VOLTAGE_DIVIDER_RATIO;

    return battery_voltage;
}

// 电量估算（锂电池 3.0V-4.2V）
int battery_percentage(void) {
    float voltage = battery_read_voltage();

    if (voltage >= 4.2f) return 100;
    if (voltage <= 3.0f) return 0;

    // 线性估算（实际应使用查表法）
    return (int)((voltage - 3.0f) / 1.2f * 100);
}
```

## 七、定时器

### 7.1 高精度定时器

```c
#include "esp_timer.h"

static esp_timer_handle_t periodic_timer;

// 定时器回调（在定时器任务中执行，非 ISR）
static void timer_callback(void* arg) {
    // 每 200ms 执行一次（5 FPS）
    process_frame();
}

esp_err_t timer_init(void) {
    esp_timer_create_args_t timer_args = {
        .callback = timer_callback,
        .arg = NULL,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "frame_timer",
    };

    esp_timer_create(&timer_args, &periodic_timer);

    // 启动周期定时器（200ms = 200000us）
    esp_timer_start_periodic(periodic_timer, 200000);

    return ESP_OK;
}

// 获取高精度时间戳
int64_t get_timestamp_us(void) {
    return esp_timer_get_time();
}
```

### 7.2 性能测量

```c
// 测量代码执行时间
#define MEASURE_START() int64_t _start = esp_timer_get_time()
#define MEASURE_END(name) do { \
    int64_t _elapsed = esp_timer_get_time() - _start; \
    ESP_LOGI(TAG, "%s: %lld us (%.2f ms)", name, _elapsed, _elapsed / 1000.0f); \
} while(0)

// 使用示例
void process_frame(void) {
    MEASURE_START();

    camera_fb_t* fb = camera_capture();
    motion_result_t motion = detect_motion(fb);

    MEASURE_END("frame processing");

    camera_release(fb);
}
```

## 八、NVS (非易失性存储)

### 8.1 存储配置参数

```c
#include "nvs_flash.h"
#include "nvs.h"

esp_err_t nvs_init(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        ret = nvs_flash_init();
    }
    return ret;
}

// 保存参数
esp_err_t save_config(const char* key, int32_t value) {
    nvs_handle_t handle;
    esp_err_t ret = nvs_open("seedling", NVS_READWRITE, &handle);
    if (ret != ESP_OK) return ret;

    ret = nvs_set_i32(handle, key, value);
    if (ret == ESP_OK) {
        nvs_commit(handle);
    }

    nvs_close(handle);
    return ret;
}

// 读取参数
int32_t load_config(const char* key, int32_t default_value) {
    nvs_handle_t handle;
    int32_t value = default_value;

    if (nvs_open("seedling", NVS_READONLY, &handle) == ESP_OK) {
        nvs_get_i32(handle, key, &value);
        nvs_close(handle);
    }

    return value;
}

// 使用示例
void config_init(void) {
    // 加载或使用默认值
    int motion_threshold = load_config("motion_th", 25);
    int idle_timeout = load_config("idle_timeout", 10);
}
```

## 九、低功耗管理

### 9.1 Light Sleep

```c
#include "esp_sleep.h"

// 配置 GPIO 唤醒
void configure_wakeup(void) {
    // 运动传感器中断唤醒
    esp_sleep_enable_gpio_wakeup();
    gpio_wakeup_enable(GPIO_NUM_4, GPIO_INTR_LOW_LEVEL);
}

// 进入浅睡眠
void enter_light_sleep(void) {
    configure_wakeup();

    // 进入 Light Sleep
    esp_light_sleep_start();

    // 唤醒后继续执行
    ESP_LOGI(TAG, "Woke up from light sleep");
}
```

### 9.2 动态频率调节

```c
#include "esp_pm.h"

void configure_power_management(void) {
    esp_pm_config_t pm_config = {
        .max_freq_mhz = 240,
        .min_freq_mhz = 80,
        .light_sleep_enable = true,
    };
    esp_pm_configure(&pm_config);
}
```

## 十、常见问题

### 10.1 I2S 噪音

```c
// 问题：麦克风读取有噪音
// 解决：增加电容滤波，检查接地

// 软件滤波（简单高通滤波）
static int16_t prev_sample = 0;
int16_t highpass_filter(int16_t sample) {
    int16_t output = sample - prev_sample;
    prev_sample = sample;
    return output;
}
```

### 10.2 摄像头初始化失败

```c
// 问题：esp_camera_init 返回错误
// 检查项：
// 1. PSRAM 是否正确配置
// 2. 引脚是否冲突
// 3. 供电是否稳定

// menuconfig 确保启用：
// CONFIG_ESP32S3_SPIRAM_SUPPORT=y
// CONFIG_SPIRAM_MODE_OCT=y
```

### 10.3 内存不足

```c
// 查看内存使用
ESP_LOGI(TAG, "Free heap: %d", esp_get_free_heap_size());
ESP_LOGI(TAG, "Free PSRAM: %d", heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
ESP_LOGI(TAG, "Largest free block: %d", heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

// 强制使用 PSRAM
uint8_t* big_buffer = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);
```
