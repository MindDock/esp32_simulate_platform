/**
 * @file main.c
 * @brief ESP32-S3 Seedling AI Pet - 主入口
 *
 * 系统架构:
 * - Core 0: 感知任务 (摄像头 + 麦克风 + CNN)
 * - Core 1: 逻辑任务 (状态机 + 输出)
 */

#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs_flash.h"

#include "camera_driver.h"
#include "audio_driver.h"
#include "motion_detector.h"
#include "audio_analyzer.h"
#include "tflite_inference.h"
#include "event_queue.h"
#include "pet_fsm.h"
#include "display_driver.h"
#include "audio_output.h"

static const char* TAG = "seedling";

// 任务句柄
static TaskHandle_t perception_task_handle = NULL;
static TaskHandle_t audio_task_handle = NULL;
static TaskHandle_t fsm_task_handle = NULL;
static TaskHandle_t output_task_handle = NULL;

// 队列
static QueueHandle_t event_queue = NULL;
static QueueHandle_t output_queue = NULL;

/**
 * @brief 感知任务 - 视觉处理
 *
 * 运行在 Core 0，负责:
 * - 摄像头帧捕获 (5 FPS)
 * - 帧差法运动检测
 * - CNN 运动分类
 */
static void perception_task(void* arg) {
    const TickType_t frame_interval = pdMS_TO_TICKS(200);  // 5 FPS
    TickType_t last_wake = xTaskGetTickCount();

    bool prev_motion = false;

    ESP_LOGI(TAG, "Perception task started on core %d", xPortGetCoreID());

    while (1) {
        vTaskDelayUntil(&last_wake, frame_interval);

        int64_t start_time = esp_timer_get_time();

        // 1. 捕获帧
        camera_fb_t* fb = camera_capture();
        if (!fb) {
            ESP_LOGW(TAG, "Frame capture failed");
            continue;
        }

        // 2. 帧差法检测
        motion_result_t motion = motion_detect(fb->buf, fb->len);

        // 3. 生成基础事件
        if (motion.has_motion && !prev_motion) {
            event_t evt = {
                .type = EVENT_MOTION_STARTED,
                .value = motion.intensity,
                .timestamp = esp_timer_get_time()
            };
            event_queue_send(&evt);
        } else if (!motion.has_motion && prev_motion) {
            event_t evt = {
                .type = EVENT_MOTION_STOPPED,
                .value = 0,
                .timestamp = esp_timer_get_time()
            };
            event_queue_send(&evt);
        }
        prev_motion = motion.has_motion;

        // 4. CNN 分类（如果有运动）
        if (motion.has_motion) {
            int motion_class;
            float confidence;

            if (tflite_classify_motion(fb->buf, fb->width, fb->height,
                                       &motion_class, &confidence) == ESP_OK) {
                if (confidence > 0.6f) {
                    event_type_t evt_type = (motion_class == MOTION_CLASS_LARGE)
                        ? EVENT_LARGE_MOTION
                        : EVENT_SMALL_MOTION;

                    event_t evt = {
                        .type = evt_type,
                        .value = confidence,
                        .timestamp = esp_timer_get_time()
                    };
                    event_queue_send(&evt);
                }
            }
        }

        // 5. 释放帧
        camera_release(fb);

        // 性能日志
        int64_t elapsed = esp_timer_get_time() - start_time;
        ESP_LOGD(TAG, "Frame processed in %lld us", elapsed);
    }
}

/**
 * @brief 音频任务
 *
 * 运行在 Core 0，负责:
 * - I2S 音频采集 (16kHz, 100ms chunks)
 * - FFT 能量分析
 * - CNN 音频分类
 */
static void audio_task(void* arg) {
    const TickType_t chunk_interval = pdMS_TO_TICKS(100);
    TickType_t last_wake = xTaskGetTickCount();

    static int16_t audio_buffer[AUDIO_CHUNK_SAMPLES];
    bool prev_sound = false;
    int chunk_count = 0;

    ESP_LOGI(TAG, "Audio task started on core %d", xPortGetCoreID());

    while (1) {
        vTaskDelayUntil(&last_wake, chunk_interval);

        // 1. 读取音频块
        size_t read = audio_read(audio_buffer, AUDIO_CHUNK_SAMPLES);
        if (read != AUDIO_CHUNK_SAMPLES) continue;

        // 2. 能量分析
        audio_result_t result = audio_analyze(audio_buffer, AUDIO_CHUNK_SAMPLES);

        // 3. 生成基础事件
        bool has_sound = !result.is_silence;
        if (has_sound && !prev_sound) {
            event_t evt = {
                .type = EVENT_SOUND_DETECTED,
                .value = result.rms,
                .timestamp = esp_timer_get_time()
            };
            event_queue_send(&evt);
        } else if (!has_sound && prev_sound) {
            event_t evt = {
                .type = EVENT_SILENCE_DETECTED,
                .value = 0,
                .timestamp = esp_timer_get_time()
            };
            event_queue_send(&evt);
        }
        prev_sound = has_sound;

        // 4. 简单人声检测
        if (has_sound && result.is_voice_like) {
            event_t evt = {
                .type = EVENT_VOICE_DETECTED,
                .value = result.rms,
                .timestamp = esp_timer_get_time()
            };
            event_queue_send(&evt);
        }

        // 5. 每秒进行一次 CNN 分类
        if (++chunk_count >= 10) {
            chunk_count = 0;

            int audio_class;
            float confidence;

            if (tflite_classify_audio(&audio_class, &confidence) == ESP_OK) {
                if (audio_class == AUDIO_CLASS_VOICE && confidence > 0.6f) {
                    event_t evt = {
                        .type = EVENT_VOICE_CLASSIFIED,
                        .value = confidence,
                        .timestamp = esp_timer_get_time()
                    };
                    event_queue_send(&evt);
                }
            }
        }
    }
}

/**
 * @brief 状态机任务
 *
 * 运行在 Core 1，负责:
 * - 事件处理
 * - 状态转换
 * - 输出命令生成
 */
static void fsm_task(void* arg) {
    static int64_t last_event_time = 0;

    ESP_LOGI(TAG, "FSM task started on core %d", xPortGetCoreID());

    while (1) {
        event_t evt;

        // 等待事件（带超时检测空闲）
        if (event_queue_receive(&evt, 1000)) {
            // 处理事件
            pet_state_t new_state = fsm_process_event(evt.type);

            if (new_state != fsm_get_current_state()) {
                ESP_LOGI(TAG, "State: %s -> %s",
                    fsm_state_name(fsm_get_current_state()),
                    fsm_state_name(new_state));

                // 发送输出命令
                output_cmd_t cmd = {
                    .state = new_state,
                    .play_sound = true
                };
                xQueueSend(output_queue, &cmd, 0);

                fsm_set_state(new_state);
            }

            last_event_time = evt.timestamp;
        } else {
            // 超时 - 检查空闲
            int64_t now = esp_timer_get_time();
            if (now - last_event_time > 10000000 &&  // 10 秒
                fsm_get_current_state() != STATE_SLEEPY) {

                fsm_set_state(STATE_SLEEPY);

                output_cmd_t cmd = {
                    .state = STATE_SLEEPY,
                    .play_sound = true
                };
                xQueueSend(output_queue, &cmd, 0);
            }
        }
    }
}

/**
 * @brief 输出任务
 *
 * 运行在 Core 1，负责:
 * - OLED 显示更新
 * - 声音播放
 */
static void output_task(void* arg) {
    ESP_LOGI(TAG, "Output task started on core %d", xPortGetCoreID());

    while (1) {
        output_cmd_t cmd;

        if (xQueueReceive(output_queue, &cmd, portMAX_DELAY) == pdTRUE) {
            // 更新显示
            display_show_state(cmd.state);

            // 播放声音
            if (cmd.play_sound) {
                audio_play_state_sound(cmd.state);
            }
        }
    }
}

/**
 * @brief 打印系统信息
 */
static void print_system_info(void) {
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "Seedling AI Pet - ESP32-S3");
    ESP_LOGI(TAG, "========================================");
    ESP_LOGI(TAG, "Free heap: %d bytes", esp_get_free_heap_size());
    ESP_LOGI(TAG, "Free PSRAM: %d bytes", heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    ESP_LOGI(TAG, "CPU frequency: %d MHz", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    ESP_LOGI(TAG, "========================================");
}

/**
 * @brief 应用主入口
 */
void app_main(void) {
    ESP_LOGI(TAG, "Initializing Seedling...");

    // 1. 初始化 NVS
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    // 2. 打印系统信息
    print_system_info();

    // 3. 初始化硬件驱动
    ESP_LOGI(TAG, "Initializing camera...");
    ESP_ERROR_CHECK(camera_init());

    ESP_LOGI(TAG, "Initializing audio input...");
    ESP_ERROR_CHECK(audio_init());

    ESP_LOGI(TAG, "Initializing display...");
    ESP_ERROR_CHECK(display_init());

    ESP_LOGI(TAG, "Initializing audio output...");
    ESP_ERROR_CHECK(audio_output_init());

    // 4. 初始化 TFLite
    ESP_LOGI(TAG, "Initializing TFLite...");
    ESP_ERROR_CHECK(tflite_init());

    // 5. 初始化模块
    ESP_LOGI(TAG, "Initializing modules...");
    motion_detector_init();
    audio_analyzer_init();
    fsm_init();

    // 6. 创建队列
    event_queue = xQueueCreate(16, sizeof(event_t));
    output_queue = xQueueCreate(8, sizeof(output_cmd_t));
    event_queue_init(event_queue);

    // 7. 创建任务
    ESP_LOGI(TAG, "Creating tasks...");

    // Core 0: 感知任务
    xTaskCreatePinnedToCore(
        perception_task,
        "perception",
        4096,
        NULL,
        5,
        &perception_task_handle,
        0
    );

    // Core 0: 音频任务
    xTaskCreatePinnedToCore(
        audio_task,
        "audio",
        2048,
        NULL,
        4,
        &audio_task_handle,
        0
    );

    // Core 1: 状态机任务
    xTaskCreatePinnedToCore(
        fsm_task,
        "fsm",
        2048,
        NULL,
        4,
        &fsm_task_handle,
        1
    );

    // Core 1: 输出任务
    xTaskCreatePinnedToCore(
        output_task,
        "output",
        2048,
        NULL,
        3,
        &output_task_handle,
        1
    );

    // 8. 显示初始状态
    display_show_state(STATE_IDLE);

    ESP_LOGI(TAG, "Seedling started successfully!");
}
