"""
运动检测推理层 - 帧差法

ESP32-S3 约束说明：
- 帧差法是 ESP32 上最常用的运动检测算法
- 只需存储 2 帧：当前帧 + 上一帧 = 38.4KB
- 计算简单：逐像素差分 + 阈值 + 计数
- 无需模型文件，代码即算法
- 推理延迟约 5-10ms，这里模拟为 20ms 下限

为什么不用 CNN：
- 第一阶段先验证帧差法是否足够
- 帧差法检测"有没有动"已经够用
- CNN 预留给"什么在动"（如果需要）
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import Optional
from perception.vision import DowngradedFrame, FRAME_WIDTH, FRAME_HEIGHT

# ==================== 算法参数 ====================
DIFF_THRESHOLD = 25       # 像素差阈值（0-255）
MOTION_PIXEL_RATIO = 0.02  # 运动像素占比阈值（2% 的像素变化视为有运动）
MIN_INFERENCE_TIME = 0.020  # 最小推理时间 20ms（模拟 ESP32 处理延迟）


@dataclass
class MotionResult:
    """运动检测结果"""
    has_motion: bool           # 是否检测到运动
    motion_ratio: float        # 运动像素占比 (0.0 - 1.0)
    motion_intensity: float    # 运动强度（平均像素差）
    inference_time_ms: float   # 推理耗时（毫秒）
    frame_id: int              # 对应的帧 ID


class MotionDetector:
    """
    帧差法运动检测器

    算法流程（模拟 ESP32 实现）：
    1. 保存上一帧
    2. 计算当前帧与上一帧的绝对差
    3. 对差值图做阈值处理
    4. 统计超过阈值的像素数量
    5. 判断是否超过运动判定比例

    内存占用分析：
    - prev_frame: 19.2KB
    - 当前帧（外部传入，不额外占用）
    - diff_map: 19.2KB（可复用 prev_frame 内存）
    - 总计约 40KB，在 512KB SRAM 预算内
    """

    def __init__(self):
        self.prev_frame: Optional[np.ndarray] = None
        self.total_pixels = FRAME_WIDTH * FRAME_HEIGHT

        print(f"[MotionDetector] 初始化")
        print(f"[MotionDetector] 差分阈值: {DIFF_THRESHOLD}")
        print(f"[MotionDetector] 运动判定比例: {MOTION_PIXEL_RATIO * 100:.1f}%")
        print(f"[MotionDetector] 最小推理延迟: {MIN_INFERENCE_TIME * 1000:.0f}ms")

    def detect(self, frame: DowngradedFrame) -> MotionResult:
        """
        执行运动检测

        参数:
            frame: 降级后的帧数据

        返回:
            MotionResult: 检测结果
        """
        start_time = time.time()

        # 第一帧无法检测运动
        if self.prev_frame is None:
            self.prev_frame = frame.data.copy()
            # 模拟最小推理延迟
            self._simulate_delay(start_time)
            return MotionResult(
                has_motion=False,
                motion_ratio=0.0,
                motion_intensity=0.0,
                inference_time_ms=(time.time() - start_time) * 1000,
                frame_id=frame.frame_id
            )

        # === 帧差计算 ===
        # ESP32: 使用整数运算，避免浮点
        diff = np.abs(
            frame.data.astype(np.int16) - self.prev_frame.astype(np.int16)
        ).astype(np.uint8)

        # === 阈值处理 ===
        motion_mask = diff > DIFF_THRESHOLD
        motion_pixel_count = np.sum(motion_mask)

        # === 运动判定 ===
        motion_ratio = motion_pixel_count / self.total_pixels
        has_motion = motion_ratio > MOTION_PIXEL_RATIO

        # === 运动强度（可选，用于后续状态机）===
        motion_intensity = 0.0
        if motion_pixel_count > 0:
            motion_intensity = np.mean(diff[motion_mask]) / 255.0

        # 更新上一帧
        self.prev_frame = frame.data.copy()

        # 模拟最小推理延迟
        self._simulate_delay(start_time)

        inference_time = (time.time() - start_time) * 1000

        return MotionResult(
            has_motion=has_motion,
            motion_ratio=motion_ratio,
            motion_intensity=motion_intensity,
            inference_time_ms=inference_time,
            frame_id=frame.frame_id
        )

    def _simulate_delay(self, start_time: float):
        """模拟 ESP32 最小推理延迟"""
        elapsed = time.time() - start_time
        if elapsed < MIN_INFERENCE_TIME:
            time.sleep(MIN_INFERENCE_TIME - elapsed)

    def reset(self):
        """重置检测器状态"""
        self.prev_frame = None

    @property
    def memory_usage_bytes(self) -> int:
        """估算内存使用量"""
        if self.prev_frame is not None:
            return self.prev_frame.nbytes  # ~19.2KB
        return 0


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from perception.vision import VisionDowngrader

    print("=" * 50)
    print("运动检测模块测试")
    print("按 Ctrl+C 退出")
    print("=" * 50)

    detector = MotionDetector()

    with VisionDowngrader() as vision:
        try:
            while True:
                frame = vision.read_frame()
                if frame is None:
                    continue

                result = detector.detect(frame)

                # 打印检测结果
                status = "🔴 运动" if result.has_motion else "⚪ 静止"
                print(f"[帧 {result.frame_id:04d}] {status} | "
                      f"变化: {result.motion_ratio * 100:5.2f}% | "
                      f"强度: {result.motion_intensity:.2f} | "
                      f"耗时: {result.inference_time_ms:.1f}ms")

        except KeyboardInterrupt:
            print("\n测试结束")
            print(f"检测器内存占用: {detector.memory_usage_bytes} 字节")
