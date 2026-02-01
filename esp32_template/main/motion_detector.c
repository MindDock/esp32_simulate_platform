/**
 * @file motion_detector.c
 * @brief 帧差法运动检测实现
 */

#include "motion_detector.h"
#include "camera_driver.h"
#include <string.h>
#include <stdlib.h>

// 配置
#define MOTION_THRESHOLD    25      // 像素差值阈值
#define MOTION_RATIO_MIN    0.02f   // 最小运动占比 (2%)

// 上一帧缓冲
static uint8_t prev_frame[CAMERA_FRAME_SIZE];
static bool has_prev_frame = false;

void motion_detector_init(void) {
    memset(prev_frame, 0, sizeof(prev_frame));
    has_prev_frame = false;
}

motion_result_t motion_detect(const uint8_t* frame, size_t len) {
    motion_result_t result = {
        .has_motion = false,
        .motion_ratio = 0.0f,
        .intensity = 0.0f
    };

    if (!has_prev_frame) {
        memcpy(prev_frame, frame, len);
        has_prev_frame = true;
        return result;
    }

    int motion_pixels = 0;
    int total_diff = 0;

    for (size_t i = 0; i < len; i++) {
        int diff = abs((int)frame[i] - (int)prev_frame[i]);
        if (diff > MOTION_THRESHOLD) {
            motion_pixels++;
            total_diff += diff;
        }
    }

    // 更新上一帧
    memcpy(prev_frame, frame, len);

    // 计算结果
    result.motion_ratio = (float)motion_pixels / len;
    result.intensity = motion_pixels > 0
        ? (float)total_diff / motion_pixels / 255.0f
        : 0.0f;
    result.has_motion = result.motion_ratio > MOTION_RATIO_MIN;

    return result;
}
