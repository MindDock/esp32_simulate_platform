/**
 * @file pet_fsm.c
 * @brief 宠物状态机实现
 */

#include "pet_fsm.h"
#include "esp_log.h"

static const char* TAG = "fsm";

static pet_state_t current_state = STATE_IDLE;

static const char* state_names[] = {
    "IDLE",
    "CURIOUS",
    "LISTENING",
    "ALERT",
    "HAPPY",
    "SLEEPY",
};

void fsm_init(void) {
    current_state = STATE_IDLE;
    ESP_LOGI(TAG, "FSM initialized, state: IDLE");
}

pet_state_t fsm_process_event(event_type_t event_type) {
    pet_state_t new_state = current_state;

    switch (current_state) {
        case STATE_IDLE:
            if (event_type == EVENT_MOTION_STARTED ||
                event_type == EVENT_SMALL_MOTION) {
                new_state = STATE_CURIOUS;
            } else if (event_type == EVENT_VOICE_DETECTED ||
                       event_type == EVENT_VOICE_CLASSIFIED) {
                new_state = STATE_LISTENING;
            } else if (event_type == EVENT_LARGE_MOTION) {
                new_state = STATE_ALERT;
            }
            break;

        case STATE_CURIOUS:
            if (event_type == EVENT_MOTION_STOPPED) {
                new_state = STATE_IDLE;
            } else if (event_type == EVENT_VOICE_DETECTED) {
                new_state = STATE_LISTENING;
            } else if (event_type == EVENT_LARGE_MOTION) {
                new_state = STATE_ALERT;
            }
            break;

        case STATE_LISTENING:
            if (event_type == EVENT_SILENCE_DETECTED) {
                new_state = STATE_IDLE;
            } else if (event_type == EVENT_MOTION_STARTED ||
                       event_type == EVENT_LARGE_MOTION) {
                new_state = STATE_HAPPY;
            }
            break;

        case STATE_ALERT:
            if (event_type == EVENT_MOTION_STOPPED) {
                new_state = STATE_IDLE;
            } else if (event_type == EVENT_VOICE_CLASSIFIED) {
                new_state = STATE_HAPPY;
            }
            break;

        case STATE_HAPPY:
            if (event_type == EVENT_MOTION_STOPPED ||
                event_type == EVENT_SILENCE_DETECTED) {
                new_state = STATE_IDLE;
            }
            break;

        case STATE_SLEEPY:
            if (event_type == EVENT_MOTION_STARTED) {
                new_state = STATE_CURIOUS;
            } else if (event_type == EVENT_VOICE_DETECTED) {
                new_state = STATE_LISTENING;
            }
            break;
    }

    // SYSTEM_IDLE 总是导致 SLEEPY
    if (event_type == EVENT_SYSTEM_IDLE && current_state != STATE_SLEEPY) {
        new_state = STATE_SLEEPY;
    }

    return new_state;
}

pet_state_t fsm_get_current_state(void) {
    return current_state;
}

void fsm_set_state(pet_state_t state) {
    current_state = state;
}

const char* fsm_state_name(pet_state_t state) {
    if (state < sizeof(state_names) / sizeof(state_names[0])) {
        return state_names[state];
    }
    return "UNKNOWN";
}
