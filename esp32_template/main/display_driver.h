/**
 * @file display_driver.h
 * @brief SSD1306 OLED 显示驱动
 */

#ifndef DISPLAY_DRIVER_H
#define DISPLAY_DRIVER_H

#include "esp_err.h"
#include "pet_fsm.h"

/**
 * @brief 初始化显示
 */
esp_err_t display_init(void);

/**
 * @brief 显示状态表情
 * @param state 当前状态
 */
void display_show_state(pet_state_t state);

/**
 * @brief 清空显示
 */
void display_clear(void);

#endif // DISPLAY_DRIVER_H
