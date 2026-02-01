/**
 * @file pet_fsm.h
 * @brief 宠物状态机
 */

#ifndef PET_FSM_H
#define PET_FSM_H

#include "event_queue.h"
#include <stdbool.h>

// 宠物状态
typedef enum {
    STATE_IDLE = 0,
    STATE_CURIOUS,
    STATE_LISTENING,
    STATE_ALERT,
    STATE_HAPPY,
    STATE_SLEEPY,
} pet_state_t;

// 输出命令
typedef struct {
    pet_state_t state;
    bool play_sound;
} output_cmd_t;

/**
 * @brief 初始化状态机
 */
void fsm_init(void);

/**
 * @brief 处理事件
 * @param event_type 事件类型
 * @return 新状态
 */
pet_state_t fsm_process_event(event_type_t event_type);

/**
 * @brief 获取当前状态
 */
pet_state_t fsm_get_current_state(void);

/**
 * @brief 设置当前状态
 */
void fsm_set_state(pet_state_t state);

/**
 * @brief 获取状态名称
 */
const char* fsm_state_name(pet_state_t state);

#endif // PET_FSM_H
