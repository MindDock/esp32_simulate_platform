# FreeRTOS 任务设计

本文档详细说明 ESP32-S3 双核架构下的 FreeRTOS 任务设计，包括任务划分、优先级、同步机制等。

## 一、ESP32-S3 双核架构

```
┌─────────────────────────────────────────────────────────────┐
│                      ESP32-S3 双核                           │
├─────────────────────────────┬───────────────────────────────┤
│         Core 0 (PRO)        │         Core 1 (APP)          │
│   协议处理 / 系统任务         │      应用任务                  │
├─────────────────────────────┼───────────────────────────────┤
│  - WiFi/BT 协议栈            │  - 用户应用逻辑               │
│  - 系统定时器                │  - 传感器采集                 │
│  - 看门狗                    │  - 推理任务                   │
└─────────────────────────────┴───────────────────────────────┘
```

## 二、任务架构

### 2.1 任务列表

| 任务名 | 核心 | 优先级 | 栈大小 | 周期 | 说明 |
|--------|------|--------|--------|------|------|
| perception_task | Core 0 | 5 | 4KB | 200ms | 感知采集与推理 |
| audio_task | Core 0 | 4 | 2KB | 100ms | 音频采集与分析 |
| fsm_task | Core 1 | 4 | 2KB | 事件驱动 | 状态机与事件处理 |
| output_task | Core 1 | 3 | 2KB | 50ms | 显示与声音输出 |
| idle_task | 双核 | 0 | - | - | 系统空闲任务 |

### 2.2 任务关系图

```
┌──────────────────────────────────────────────────────────────────┐
│                           Core 0                                  │
│  ┌─────────────────┐    ┌─────────────────┐                      │
│  │ perception_task │    │   audio_task    │                      │
│  │  (摄像头+CNN)    │    │  (麦克风+FFT)   │                      │
│  └────────┬────────┘    └────────┬────────┘                      │
│           │                      │                                │
│           ▼                      ▼                                │
│  ┌─────────────────────────────────────────┐                     │
│  │            event_queue (事件队列)         │                     │
│  └─────────────────────────────────────────┘                     │
│                         │                                         │
└─────────────────────────┼─────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────┼─────────────────────────────────────────┐
│                         │               Core 1                    │
│  ┌─────────────────────────────────────────┐                     │
│  │              fsm_task (状态机)           │                     │
│  └─────────────────────────────────────────┘                     │
│                         │                                         │
│                         ▼                                         │
│  ┌─────────────────────────────────────────┐                     │
│  │            output_queue (输出队列)        │                     │
│  └─────────────────────────────────────────┘                     │
│                         │                                         │
│                         ▼                                         │
│  ┌─────────────────────────────────────────┐                     │
│  │            output_task (输出)            │                     │
│  │         OLED 显示 + 喇叭播放              │                     │
│  └─────────────────────────────────────────┘                     │
└───────────────────────────────────────────────────────────────────┘
```

## 三、任务实现

### 3.1 感知任务 (perception_task)

```c
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

// 事件队列（跨任务通信）
static QueueHandle_t event_queue;

// 事件类型
typedef enum {
    EVENT_MOTION_STARTED,
    EVENT_MOTION_STOPPED,
    EVENT_SMALL_MOTION,
    EVENT_LARGE_MOTION,
} event_type_t;

typedef struct {
    event_type_t type;
    float value;
    int64_t timestamp;
} event_t;

void perception_task(void* arg) {
    const TickType_t frame_interval = pdMS_TO_TICKS(200);  // 5 FPS
    TickType_t last_wake = xTaskGetTickCount();

    // 上一次运动状态
    bool prev_motion = false;

    while (1) {
        // 等待下一帧时间点
        vTaskDelayUntil(&last_wake, frame_interval);

        // 1. 捕获帧
        camera_fb_t* fb = camera_capture();
        if (!fb) continue;

        // 2. 帧差法检测
        motion_result_t motion = detect_motion(fb);

        // 3. 生成基础事件
        if (motion.has_motion && !prev_motion) {
            event_t evt = {
                .type = EVENT_MOTION_STARTED,
                .value = motion.motion_intensity,
                .timestamp = esp_timer_get_time()
            };
            xQueueSend(event_queue, &evt, 0);
        } else if (!motion.has_motion && prev_motion) {
            event_t evt = {
                .type = EVENT_MOTION_STOPPED,
                .value = 0,
                .timestamp = esp_timer_get_time()
            };
            xQueueSend(event_queue, &evt, 0);
        }
        prev_motion = motion.has_motion;

        // 4. CNN 分类（如果有运动）
        if (motion.has_motion) {
            int motion_class;
            float confidence;
            tflite_classify_motion(fb->buf, fb->len, &motion_class, &confidence);

            if (confidence > 0.6f) {
                event_t evt = {
                    .type = (motion_class == 2) ? EVENT_LARGE_MOTION : EVENT_SMALL_MOTION,
                    .value = confidence,
                    .timestamp = esp_timer_get_time()
                };
                xQueueSend(event_queue, &evt, 0);
            }
        }

        // 5. 释放帧
        camera_release(fb);
    }
}
```

### 3.2 音频任务 (audio_task)

```c
// 音频事件类型
typedef enum {
    EVENT_SOUND_DETECTED,
    EVENT_VOICE_DETECTED,
    EVENT_SILENCE_DETECTED,
    EVENT_VOICE_CLASSIFIED,
} audio_event_type_t;

void audio_task(void* arg) {
    const TickType_t chunk_interval = pdMS_TO_TICKS(100);  // 100ms per chunk
    TickType_t last_wake = xTaskGetTickCount();

    // 音频分类缓冲
    static int16_t audio_history[16000];  // 1 秒
    int history_pos = 0;

    // 上一次状态
    bool prev_sound = false;

    while (1) {
        vTaskDelayUntil(&last_wake, chunk_interval);

        // 1. 读取音频块
        static int16_t chunk[1600];
        size_t read = audio_read(chunk, 1600);
        if (read != 1600) continue;

        // 2. 能量分析
        audio_result_t result = analyze_audio(chunk, 1600);

        // 3. 生成基础事件
        bool has_sound = !result.is_silence;
        if (has_sound && !prev_sound) {
            event_t evt = {
                .type = EVENT_SOUND_DETECTED,
                .value = result.rms,
                .timestamp = esp_timer_get_time()
            };
            xQueueSend(event_queue, &evt, 0);
        } else if (!has_sound && prev_sound) {
            event_t evt = {
                .type = EVENT_SILENCE_DETECTED,
                .value = 0,
                .timestamp = esp_timer_get_time()
            };
            xQueueSend(event_queue, &evt, 0);
        }
        prev_sound = has_sound;

        // 4. 简单人声检测（基于频率特征）
        if (has_sound && result.is_voice_like) {
            event_t evt = {
                .type = EVENT_VOICE_DETECTED,
                .value = result.rms,
                .timestamp = esp_timer_get_time()
            };
            xQueueSend(event_queue, &evt, 0);
        }

        // 5. 累积音频历史
        memcpy(&audio_history[history_pos], chunk, 1600 * sizeof(int16_t));
        history_pos = (history_pos + 1600) % 16000;

        // 6. 每秒进行一次 CNN 分类
        static int chunk_count = 0;
        if (++chunk_count >= 10) {
            chunk_count = 0;

            int audio_class;
            float confidence;
            tflite_classify_audio(audio_history, 16000, &audio_class, &confidence);

            if (audio_class == 2 && confidence > 0.6f) {  // VOICE
                event_t evt = {
                    .type = EVENT_VOICE_CLASSIFIED,
                    .value = confidence,
                    .timestamp = esp_timer_get_time()
                };
                xQueueSend(event_queue, &evt, 0);
            }
        }
    }
}
```

### 3.3 状态机任务 (fsm_task)

```c
// 输出队列
static QueueHandle_t output_queue;

// 输出命令
typedef struct {
    pet_state_t state;
    bool play_sound;
    const char* sound_file;
} output_cmd_t;

void fsm_task(void* arg) {
    static pet_state_t current_state = STATE_IDLE;
    static int64_t last_event_time = 0;

    event_t evt;

    while (1) {
        // 等待事件（带超时，用于检测空闲）
        if (xQueueReceive(event_queue, &evt, pdMS_TO_TICKS(1000))) {
            // 处理事件
            pet_state_t new_state = process_event(current_state, evt.type);

            if (new_state != current_state) {
                ESP_LOGI(TAG, "State: %s -> %s",
                    state_names[current_state],
                    state_names[new_state]);

                // 发送输出命令
                output_cmd_t cmd = {
                    .state = new_state,
                    .play_sound = true,
                    .sound_file = get_state_sound(new_state)
                };
                xQueueSend(output_queue, &cmd, 0);

                current_state = new_state;
            }

            last_event_time = evt.timestamp;
        } else {
            // 超时 - 检查空闲
            int64_t now = esp_timer_get_time();
            if (now - last_event_time > 10000000 &&  // 10 秒
                current_state != STATE_SLEEPY) {

                current_state = STATE_SLEEPY;

                output_cmd_t cmd = {
                    .state = STATE_SLEEPY,
                    .play_sound = true,
                    .sound_file = "yawn.wav"
                };
                xQueueSend(output_queue, &cmd, 0);
            }
        }
    }
}

// 状态转换逻辑
pet_state_t process_event(pet_state_t state, event_type_t event) {
    switch (state) {
        case STATE_IDLE:
            if (event == EVENT_MOTION_STARTED || event == EVENT_SMALL_MOTION)
                return STATE_CURIOUS;
            if (event == EVENT_VOICE_DETECTED || event == EVENT_VOICE_CLASSIFIED)
                return STATE_LISTENING;
            if (event == EVENT_LARGE_MOTION)
                return STATE_ALERT;
            break;

        case STATE_CURIOUS:
            if (event == EVENT_MOTION_STOPPED)
                return STATE_IDLE;
            if (event == EVENT_VOICE_DETECTED)
                return STATE_LISTENING;
            if (event == EVENT_LARGE_MOTION)
                return STATE_ALERT;
            break;

        case STATE_LISTENING:
            if (event == EVENT_SILENCE_DETECTED)
                return STATE_IDLE;
            if (event == EVENT_MOTION_STARTED || event == EVENT_LARGE_MOTION)
                return STATE_HAPPY;
            break;

        case STATE_ALERT:
            if (event == EVENT_MOTION_STOPPED)
                return STATE_IDLE;
            if (event == EVENT_VOICE_CLASSIFIED)
                return STATE_HAPPY;
            break;

        case STATE_HAPPY:
            if (event == EVENT_MOTION_STOPPED && event == EVENT_SILENCE_DETECTED)
                return STATE_IDLE;
            break;

        case STATE_SLEEPY:
            if (event == EVENT_MOTION_STARTED)
                return STATE_CURIOUS;
            if (event == EVENT_VOICE_DETECTED)
                return STATE_LISTENING;
            break;
    }

    return state;  // 无变化
}
```

### 3.4 输出任务 (output_task)

```c
void output_task(void* arg) {
    output_cmd_t cmd;

    while (1) {
        if (xQueueReceive(output_queue, &cmd, portMAX_DELAY)) {
            // 1. 更新显示
            show_expression(cmd.state);

            // 2. 播放声音
            if (cmd.play_sound && cmd.sound_file) {
                play_sound(cmd.sound_file);
            }

            // 3. 更新 LED
            update_led_color(get_state_color(cmd.state));
        }
    }
}

// 获取状态颜色
rgb_t get_state_color(pet_state_t state) {
    switch (state) {
        case STATE_IDLE:      return (rgb_t){50, 50, 50};      // 暗灰
        case STATE_CURIOUS:   return (rgb_t){100, 200, 255};   // 浅蓝
        case STATE_LISTENING: return (rgb_t){255, 200, 100};   // 暖黄
        case STATE_ALERT:     return (rgb_t){255, 150, 0};     // 橙色
        case STATE_HAPPY:     return (rgb_t){100, 255, 100};   // 绿色
        case STATE_SLEEPY:    return (rgb_t){100, 50, 150};    // 紫色
        default:              return (rgb_t){0, 0, 0};
    }
}
```

## 四、任务创建与启动

### 4.1 主函数

```c
void app_main(void) {
    // 1. 初始化硬件
    ESP_ERROR_CHECK(nvs_init());
    ESP_ERROR_CHECK(camera_init());
    ESP_ERROR_CHECK(audio_init());
    ESP_ERROR_CHECK(speaker_init());
    ESP_ERROR_CHECK(oled_init());
    ESP_ERROR_CHECK(tflite_init());

    // 2. 创建队列
    event_queue = xQueueCreate(16, sizeof(event_t));
    output_queue = xQueueCreate(8, sizeof(output_cmd_t));

    // 3. 创建任务（绑定到指定核心）

    // Core 0: 感知任务
    xTaskCreatePinnedToCore(
        perception_task,        // 函数
        "perception",           // 名称
        4096,                   // 栈大小（字节）
        NULL,                   // 参数
        5,                      // 优先级
        NULL,                   // 任务句柄
        0                       // 核心 0
    );

    // Core 0: 音频任务
    xTaskCreatePinnedToCore(
        audio_task,
        "audio",
        2048,
        NULL,
        4,
        NULL,
        0
    );

    // Core 1: 状态机任务
    xTaskCreatePinnedToCore(
        fsm_task,
        "fsm",
        2048,
        NULL,
        4,
        NULL,
        1
    );

    // Core 1: 输出任务
    xTaskCreatePinnedToCore(
        output_task,
        "output",
        2048,
        NULL,
        3,
        NULL,
        1
    );

    ESP_LOGI(TAG, "Seedling started!");
}
```

## 五、同步机制

### 5.1 队列 (Queue)

```c
// 创建队列
QueueHandle_t queue = xQueueCreate(
    10,                 // 队列长度
    sizeof(event_t)     // 每个元素大小
);

// 发送（非阻塞）
BaseType_t sent = xQueueSend(queue, &event, 0);
if (sent != pdTRUE) {
    ESP_LOGW(TAG, "Queue full, event dropped");
}

// 发送（从 ISR）
BaseType_t xHigherPriorityTaskWoken = pdFALSE;
xQueueSendFromISR(queue, &event, &xHigherPriorityTaskWoken);
portYIELD_FROM_ISR(xHigherPriorityTaskWoken);

// 接收（阻塞）
event_t event;
if (xQueueReceive(queue, &event, portMAX_DELAY) == pdTRUE) {
    // 处理事件
}

// 接收（带超时）
if (xQueueReceive(queue, &event, pdMS_TO_TICKS(1000)) == pdTRUE) {
    // 处理事件
} else {
    // 超时
}
```

### 5.2 互斥锁 (Mutex)

```c
// 创建互斥锁
SemaphoreHandle_t mutex = xSemaphoreCreateMutex();

// 获取锁
if (xSemaphoreTake(mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
    // 临界区
    // ...

    // 释放锁
    xSemaphoreGive(mutex);
}
```

### 5.3 事件组 (Event Group)

```c
// 创建事件组
EventGroupHandle_t events = xEventGroupCreate();

// 事件位定义
#define EVENT_CAMERA_READY  (1 << 0)
#define EVENT_AUDIO_READY   (1 << 1)
#define EVENT_ALL_READY     (EVENT_CAMERA_READY | EVENT_AUDIO_READY)

// 设置事件位
xEventGroupSetBits(events, EVENT_CAMERA_READY);

// 等待多个事件
EventBits_t bits = xEventGroupWaitBits(
    events,
    EVENT_ALL_READY,    // 等待的位
    pdTRUE,             // 退出时清除
    pdTRUE,             // 等待所有位
    pdMS_TO_TICKS(5000) // 超时
);

if ((bits & EVENT_ALL_READY) == EVENT_ALL_READY) {
    // 所有准备就绪
}
```

## 六、任务优先级设计

### 6.1 优先级分配原则

```
高优先级
   ▲
   │  6: 摄像头 DMA ISR
   │  5: perception_task（帧处理时间敏感）
   │  4: audio_task（采样时间敏感）
   │  4: fsm_task（事件响应）
   │  3: output_task（显示更新）
   │  2: 后台任务（日志、监控）
   │  1: WiFi/BT 协议栈
   │  0: Idle 任务
   ▼
低优先级
```

### 6.2 避免优先级反转

```c
// 使用优先级继承互斥锁
SemaphoreHandle_t resource_mutex = xSemaphoreCreateMutex();

// 低优先级任务持有锁时，如果高优先级任务等待，
// 低优先级任务会临时提升优先级
```

## 七、栈大小估算

### 7.1 栈使用监控

```c
// 查看任务栈使用情况
void print_stack_usage(void) {
    TaskStatus_t *task_status_array;
    volatile UBaseType_t num_tasks;

    num_tasks = uxTaskGetNumberOfTasks();
    task_status_array = pvPortMalloc(num_tasks * sizeof(TaskStatus_t));

    if (task_status_array != NULL) {
        num_tasks = uxTaskGetSystemState(task_status_array, num_tasks, NULL);

        ESP_LOGI(TAG, "Task Stack Usage:");
        for (int i = 0; i < num_tasks; i++) {
            ESP_LOGI(TAG, "  %s: %d words free",
                task_status_array[i].pcTaskName,
                task_status_array[i].usStackHighWaterMark);
        }

        vPortFree(task_status_array);
    }
}
```

### 7.2 栈大小建议

| 任务 | 建议栈大小 | 主要消耗 |
|------|------------|----------|
| perception_task | 4KB | TFLite 推理、帧缓冲 |
| audio_task | 2KB | FFT 工作区、音频缓冲 |
| fsm_task | 2KB | 状态机逻辑 |
| output_task | 2KB | 帧缓冲、音频播放 |

## 八、调试技巧

### 8.1 任务状态监控

```c
// 定时打印系统状态
void monitor_task(void* arg) {
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(10000));  // 每 10 秒

        // 内存
        ESP_LOGI(TAG, "Free heap: %d", esp_get_free_heap_size());

        // 栈使用
        print_stack_usage();

        // CPU 使用率（需要启用 configGENERATE_RUN_TIME_STATS）
        #if configGENERATE_RUN_TIME_STATS
        char stats[512];
        vTaskGetRunTimeStats(stats);
        ESP_LOGI(TAG, "CPU Usage:\n%s", stats);
        #endif
    }
}
```

### 8.2 死锁检测

```c
// 在 sdkconfig 中启用
// CONFIG_FREERTOS_CHECK_MUTEX_GIVEN_BY_OWNER=y

// 使用断言检查
configASSERT(xSemaphoreTake(mutex, pdMS_TO_TICKS(1000)) == pdTRUE);
```

## 九、性能优化

### 9.1 减少上下文切换

```c
// 批量处理事件
void fsm_task_optimized(void* arg) {
    event_t events[8];
    int count;

    while (1) {
        count = 0;

        // 一次性读取所有待处理事件
        while (count < 8 &&
               xQueueReceive(event_queue, &events[count], count == 0 ? portMAX_DELAY : 0) == pdTRUE) {
            count++;
        }

        // 批量处理
        for (int i = 0; i < count; i++) {
            process_event(events[i]);
        }
    }
}
```

### 9.2 避免阻塞

```c
// 使用非阻塞操作
if (xQueueSend(queue, &event, 0) != pdTRUE) {
    // 队列满，记录但不阻塞
    dropped_events++;
}

// 使用通知代替队列（更轻量）
xTaskNotifyGive(target_task);
ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
```

## 十、典型问题排查

### 10.1 任务饥饿

```
症状：低优先级任务得不到执行
原因：高优先级任务持续运行

解决：
1. 确保高优先级任务有阻塞点（vTaskDelay, xQueueReceive）
2. 调整优先级
3. 使用 taskYIELD() 主动让出
```

### 10.2 栈溢出

```
症状：随机崩溃，HardFault

解决：
1. 启用栈溢出检测
   CONFIG_FREERTOS_CHECK_STACKOVERFLOW=y

2. 增加栈大小

3. 减少局部变量（使用 static 或动态分配）
```

### 10.3 队列满

```
症状：事件丢失

解决：
1. 增加队列长度
2. 提高消费者优先级
3. 使用环形缓冲覆盖旧数据
```
