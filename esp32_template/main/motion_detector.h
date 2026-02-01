/**
 * @file motion_detector.h
 * @brief 帧差法运动检测
 */

#ifndef MOTION_DETECTOR_H
#define MOTION_DETECTOR_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

// 运动检测结果
typedef struct {
    bool has_motion;        // 是否有运动
    float motion_ratio;     // 变化像素占比
    float intensity;        // 运动强度
} motion_result_t;

/**
 * @brief 初始化运动检测器
 */
void motion_detector_init(void);

/**
 * @brief 检测运动
 * @param frame 灰度帧数据
 * @param len 数据长度
 * @return 检测结果
 */
motion_result_t motion_detect(const uint8_t* frame, size_t len);

#endif // MOTION_DETECTOR_H
