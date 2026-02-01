# ESP32-S3 部署指南

## 一、硬件选型

### 推荐配置（~100 元）

| 组件 | 推荐型号 | 参考价格 | 说明 |
|------|----------|----------|------|
| 主控 | ESP32-S3-WROOM-1 (N8R8) | ¥25 | 8MB Flash + 8MB PSRAM |
| 摄像头 | OV2640 模块 | ¥15 | QQVGA 灰度直出 |
| 麦克风 | INMP441 I2S 数字麦克风 | ¥8 | 无需 ADC |
| 屏幕 | 0.96" SSD1306 OLED | ¥10 | 128×64，显示表情 |
| 喇叭 | MAX98357 I2S DAC + 小喇叭 | ¥12 | 播放声音 |
| 电源 | 3.7V 锂电池 + TP4056 模块 | ¥15 | |
| 外壳 | 3D 打印 | ¥10 | 可选 |
| **总计** | | **~¥95** | |

### 引脚分配

```
ESP32-S3 GPIO 分配

摄像头 (OV2640):
├── SIOD (I2C SDA): GPIO 4
├── SIOC (I2C SCL): GPIO 5
├── VSYNC: GPIO 6
├── HREF: GPIO 7
├── PCLK: GPIO 13
├── XCLK: GPIO 15
└── D0-D7: GPIO 11, 9, 8, 10, 12, 18, 17, 16

麦克风 (INMP441):
├── SCK: GPIO 42
├── WS: GPIO 41
└── SD: GPIO 2

屏幕 (SSD1306):
├── SDA: GPIO 38
└── SCL: GPIO 39

喇叭 (MAX98357):
├── BCLK: GPIO 45
├── LRC: GPIO 46
└── DIN: GPIO 47

电源监测:
└── VBAT (ADC): GPIO 1
```

## 二、开发环境

### 1. 安装 ESP-IDF

```bash
# 克隆 ESP-IDF
git clone --recursive https://github.com/espressif/esp-idf.git
cd esp-idf
git checkout v5.1  # 使用稳定版本

# 安装工具链
./install.sh esp32s3

# 设置环境变量
. ./export.sh
```

### 2. 添加必要组件

```bash
# 创建项目
idf.py create-project seedling_esp32
cd seedling_esp32

# 添加摄像头驱动
idf.py add-dependency "espressif/esp32-camera"

# 添加 TensorFlow Lite Micro
idf.py add-dependency "espressif/esp-tflite-micro"

# 添加 ESP-DSP（优化运算）
idf.py add-dependency "espressif/esp-dsp"
```

### 3. 项目结构

```
seedling_esp32/
├── main/
│   ├── CMakeLists.txt
│   ├── main.c                    # 入口
│   ├── camera_driver.c           # 摄像头驱动
│   ├── camera_driver.h
│   ├── audio_driver.c            # I2S 麦克风
│   ├── audio_driver.h
│   ├── tflite_inference.c        # CNN 推理
│   ├── tflite_inference.h
│   ├── event_queue.c             # 事件队列
│   ├── event_queue.h
│   ├── pet_fsm.c                 # 状态机
│   ├── pet_fsm.h
│   ├── display_driver.c          # OLED 显示
│   ├── display_driver.h
│   ├── audio_output.c            # 喇叭输出
│   └── audio_output.h
├── models/
│   ├── motion_model_data.h       # 量化后的运动模型
│   └── audio_model_data.h        # 量化后的音频模型
├── resources/
│   └── sounds/                   # 音频文件
├── CMakeLists.txt
├── sdkconfig.defaults            # 默认配置
└── partitions.csv                # 分区表
```

## 三、代码移植

### 1. 摄像头驱动

```c
// camera_driver.c
#include "esp_camera.h"

#define CAM_PIN_PWDN    -1
#define CAM_PIN_RESET   -1
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD    4
#define CAM_PIN_SIOC    5
// ... 其他引脚定义

static camera_config_t camera_config = {
    .pin_pwdn = CAM_PIN_PWDN,
    .pin_reset = CAM_PIN_RESET,
    .pin_xclk = CAM_PIN_XCLK,
    // ... 其他引脚
    .xclk_freq_hz = 20000000,
    .pixel_format = PIXFORMAT_GRAYSCALE,  // 灰度格式
    .frame_size = FRAMESIZE_QQVGA,        // 160x120
    .jpeg_quality = 12,
    .fb_count = 2,
    .fb_location = CAMERA_FB_IN_PSRAM,
    .grab_mode = CAMERA_GRAB_LATEST,
};

esp_err_t camera_init(void) {
    return esp_camera_init(&camera_config);
}

camera_fb_t* camera_capture(void) {
    return esp_camera_fb_get();
}

void camera_release(camera_fb_t* fb) {
    esp_camera_fb_return(fb);
}
```

### 2. 麦克风驱动

```c
// audio_driver.c
#include "driver/i2s.h"

#define I2S_NUM         I2S_NUM_0
#define I2S_SCK_PIN     42
#define I2S_WS_PIN      41
#define I2S_SD_PIN      2
#define SAMPLE_RATE     16000
#define CHUNK_SIZE      1600  // 100ms

static i2s_config_t i2s_config = {
    .mode = I2S_MODE_MASTER | I2S_MODE_RX,
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 1024,
    .use_apll = false,
};

esp_err_t audio_init(void) {
    i2s_driver_install(I2S_NUM, &i2s_config, 0, NULL);
    // ... 配置引脚
    return ESP_OK;
}

size_t audio_read(int16_t* buffer, size_t samples) {
    size_t bytes_read;
    i2s_read(I2S_NUM, buffer, samples * sizeof(int16_t),
             &bytes_read, portMAX_DELAY);
    return bytes_read / sizeof(int16_t);
}
```

### 3. TFLite 推理

```c
// tflite_inference.c
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "motion_model_data.h"

static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

// 张量内存池
constexpr int kTensorArenaSize = 10 * 1024;
static uint8_t tensor_arena[kTensorArenaSize];

esp_err_t tflite_init(void) {
    // 加载模型
    const tflite::Model* model = tflite::GetModel(motion_model_tflite);

    // 注册操作
    static tflite::MicroMutableOpResolver<6> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddRelu();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();

    // 创建解释器
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    interpreter->AllocateTensors();
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    return ESP_OK;
}

int tflite_classify(const int8_t* input_data, float* confidence) {
    // 复制输入
    memcpy(input_tensor->data.int8, input_data, input_tensor->bytes);

    // 推理
    interpreter->Invoke();

    // 获取结果
    int8_t* output = output_tensor->data.int8;
    int max_idx = 0;
    int8_t max_val = output[0];

    for (int i = 1; i < 3; i++) {
        if (output[i] > max_val) {
            max_val = output[i];
            max_idx = i;
        }
    }

    // 反量化置信度
    *confidence = (max_val - output_tensor->params.zero_point)
                  * output_tensor->params.scale;

    return max_idx;
}
```

### 4. 状态机

```c
// pet_fsm.c
typedef enum {
    STATE_IDLE,
    STATE_CURIOUS,
    STATE_LISTENING,
    STATE_ALERT,
    STATE_HAPPY,
    STATE_SLEEPY,
} pet_state_t;

typedef enum {
    EVENT_MOTION_STARTED,
    EVENT_MOTION_STOPPED,
    EVENT_LARGE_MOTION,
    EVENT_SMALL_MOTION,
    EVENT_VOICE_DETECTED,
    EVENT_SILENCE,
    EVENT_SYSTEM_IDLE,
} event_type_t;

static pet_state_t current_state = STATE_IDLE;

pet_state_t fsm_process_event(event_type_t event) {
    switch (current_state) {
        case STATE_IDLE:
            if (event == EVENT_MOTION_STARTED ||
                event == EVENT_SMALL_MOTION) {
                return STATE_CURIOUS;
            }
            if (event == EVENT_VOICE_DETECTED) {
                return STATE_LISTENING;
            }
            if (event == EVENT_LARGE_MOTION) {
                return STATE_ALERT;
            }
            break;

        case STATE_CURIOUS:
            if (event == EVENT_MOTION_STOPPED) {
                return STATE_IDLE;
            }
            if (event == EVENT_VOICE_DETECTED) {
                return STATE_LISTENING;
            }
            if (event == EVENT_LARGE_MOTION) {
                return STATE_ALERT;
            }
            break;

        // ... 其他状态
    }

    // SYSTEM_IDLE 总是导致 SLEEPY
    if (event == EVENT_SYSTEM_IDLE && current_state != STATE_SLEEPY) {
        return STATE_SLEEPY;
    }

    return current_state;
}
```

## 四、内存配置

### sdkconfig.defaults

```ini
# PSRAM 配置
CONFIG_ESP32S3_SPIRAM_SUPPORT=y
CONFIG_SPIRAM_MODE_OCT=y
CONFIG_SPIRAM_SPEED_80M=y

# 摄像头帧缓冲放 PSRAM
CONFIG_CAMERA_TASK_STACK_SIZE=4096

# 堆内存分配策略
CONFIG_SPIRAM_USE_MALLOC=y
CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL=4096

# TFLite 优化
CONFIG_TFLITE_USE_ESP_NN=y
```

### 分区表 (partitions.csv)

```csv
# Name,   Type, SubType, Offset,  Size,   Flags
nvs,      data, nvs,     0x9000,  0x6000,
phy_init, data, phy,     0xf000,  0x1000,
factory,  app,  factory, 0x10000, 1M,
storage,  data, spiffs,  ,        512K,
```

## 五、测试与调试

### 串口日志

```c
// 启用详细日志
#define LOG_LOCAL_LEVEL ESP_LOG_VERBOSE
#include "esp_log.h"

static const char* TAG = "seedling";

ESP_LOGI(TAG, "Motion type: %d, confidence: %.2f", type, conf);
ESP_LOGD(TAG, "Inference time: %lld us", elapsed_us);
```

### 性能监控

```c
// 监控推理延迟
int64_t start = esp_timer_get_time();
int result = tflite_classify(input, &confidence);
int64_t elapsed = esp_timer_get_time() - start;

ESP_LOGI(TAG, "Inference: %lld us (%.1f ms)", elapsed, elapsed / 1000.0);

// 监控内存
ESP_LOGI(TAG, "Free heap: %d", esp_get_free_heap_size());
ESP_LOGI(TAG, "Free PSRAM: %d", esp_get_free_internal_heap_size());
```

### OTA 更新

```c
// 支持无线更新固件和模型
#include "esp_ota_ops.h"

// 预留 OTA 分区
// 可以单独更新模型而不更新固件
```

## 六、优化技巧

### 1. 双核利用

```c
// Core 0: 感知和推理
xTaskCreatePinnedToCore(
    perception_task, "percept",
    4096, NULL, 5, NULL, 0
);

// Core 1: 事件处理和输出
xTaskCreatePinnedToCore(
    fsm_task, "fsm",
    2048, NULL, 4, NULL, 1
);
```

### 2. DMA 零拷贝

```c
// 摄像头和 I2S 都使用 DMA
// 数据直接传输到内存，不占用 CPU
```

### 3. 模型权重放 Flash

```c
// 使用 DROM（数据只读存储器）
// 模型权重不占用 SRAM
__attribute__((section(".rodata")))
const unsigned char motion_model_data[] = { ... };
```

## 七、常见问题

### 内存不足

```c
// 减少帧缓冲数量
camera_config.fb_count = 1;

// 使用更小的张量内存池
constexpr int kTensorArenaSize = 8 * 1024;

// 确保大缓冲区放 PSRAM
uint8_t* buffer = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);
```

### 推理延迟过高

```c
// 1. 启用 ESP-NN 优化
// 在 sdkconfig 中启用 CONFIG_TFLITE_USE_ESP_NN

// 2. 降低模型复杂度
// 减少通道数或层数

// 3. 使用 int8 量化
// 比 float32 快 2-4 倍
```

### 摄像头帧率低

```c
// 1. 提高 XCLK 频率
camera_config.xclk_freq_hz = 20000000;

// 2. 使用 PSRAM 存储帧
camera_config.fb_location = CAMERA_FB_IN_PSRAM;

// 3. 减少分辨率
camera_config.frame_size = FRAMESIZE_QQVGA;  // 160x120
```
