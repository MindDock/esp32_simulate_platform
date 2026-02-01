/**
 * @file event_queue.h
 * @brief 事件队列
 */

#ifndef EVENT_QUEUE_H
#define EVENT_QUEUE_H

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include <stdint.h>
#include <stdbool.h>

// 事件类型
typedef enum {
    EVENT_MOTION_STARTED,
    EVENT_MOTION_STOPPED,
    EVENT_SMALL_MOTION,
    EVENT_LARGE_MOTION,
    EVENT_SOUND_DETECTED,
    EVENT_VOICE_DETECTED,
    EVENT_SILENCE_DETECTED,
    EVENT_VOICE_CLASSIFIED,
    EVENT_SYSTEM_IDLE,
} event_type_t;

// 事件结构
typedef struct {
    event_type_t type;
    float value;
    int64_t timestamp;
} event_t;

/**
 * @brief 初始化事件队列
 * @param queue FreeRTOS 队列句柄
 */
void event_queue_init(QueueHandle_t queue);

/**
 * @brief 发送事件
 * @param event 事件指针
 * @return true 成功，false 队列满
 */
bool event_queue_send(const event_t* event);

/**
 * @brief 接收事件
 * @param event 输出事件
 * @param timeout_ms 超时毫秒
 * @return true 收到事件，false 超时
 */
bool event_queue_receive(event_t* event, uint32_t timeout_ms);

/**
 * @brief 获取事件名称
 */
const char* event_type_name(event_type_t type);

#endif // EVENT_QUEUE_H
