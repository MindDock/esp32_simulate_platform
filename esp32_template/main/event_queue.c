/**
 * @file event_queue.c
 * @brief 事件队列实现
 */

#include "event_queue.h"
#include "esp_log.h"

static const char* TAG = "event_queue";
static QueueHandle_t g_event_queue = NULL;

static const char* event_names[] = {
    "MOTION_STARTED",
    "MOTION_STOPPED",
    "SMALL_MOTION",
    "LARGE_MOTION",
    "SOUND_DETECTED",
    "VOICE_DETECTED",
    "SILENCE_DETECTED",
    "VOICE_CLASSIFIED",
    "SYSTEM_IDLE",
};

void event_queue_init(QueueHandle_t queue) {
    g_event_queue = queue;
    ESP_LOGI(TAG, "Event queue initialized");
}

bool event_queue_send(const event_t* event) {
    if (!g_event_queue) return false;

    BaseType_t ret = xQueueSend(g_event_queue, event, 0);
    if (ret != pdTRUE) {
        ESP_LOGW(TAG, "Event queue full, dropping: %s",
            event_type_name(event->type));
        return false;
    }

    ESP_LOGD(TAG, "Event sent: %s (%.2f)",
        event_type_name(event->type), event->value);
    return true;
}

bool event_queue_receive(event_t* event, uint32_t timeout_ms) {
    if (!g_event_queue) return false;

    return xQueueReceive(
        g_event_queue,
        event,
        pdMS_TO_TICKS(timeout_ms)
    ) == pdTRUE;
}

const char* event_type_name(event_type_t type) {
    if (type < sizeof(event_names) / sizeof(event_names[0])) {
        return event_names[type];
    }
    return "UNKNOWN";
}
