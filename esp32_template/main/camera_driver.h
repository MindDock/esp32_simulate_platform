/**
 * @file camera_driver.h
 * @brief OV2640 摄像头驱动
 */

#ifndef CAMERA_DRIVER_H
#define CAMERA_DRIVER_H

#include "esp_camera.h"
#include "esp_err.h"

// 帧配置
#define CAMERA_FRAME_WIDTH  160
#define CAMERA_FRAME_HEIGHT 120
#define CAMERA_FRAME_SIZE   (CAMERA_FRAME_WIDTH * CAMERA_FRAME_HEIGHT)

/**
 * @brief 初始化摄像头
 * @return ESP_OK 成功，其他失败
 */
esp_err_t camera_init(void);

/**
 * @brief 捕获一帧
 * @return 帧缓冲指针，使用后需调用 camera_release
 */
camera_fb_t* camera_capture(void);

/**
 * @brief 释放帧缓冲
 * @param fb 帧缓冲指针
 */
void camera_release(camera_fb_t* fb);

#endif // CAMERA_DRIVER_H
