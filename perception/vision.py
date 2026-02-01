"""
视觉感知降级层 - 模拟 ESP32-S3 + OV2640 摄像头能力

ESP32-S3 约束说明：
- OV2640 摄像头支持 QQVGA (160×120) 灰度输出
- ESP32-S3 SRAM 只有 512KB，存储 160×120 灰度图 = 19.2KB/帧
- 实际处理能力约 5-10 FPS（取决于其他任务负载）
- 我们严格限制为 5 FPS，预留算力给其他模块
"""

import cv2
import numpy as np
import time
from dataclasses import dataclass
from typing import Optional, Tuple

# ==================== 硬件约束常量 ====================
FRAME_WIDTH = 160       # ESP32 QQVGA 宽度
FRAME_HEIGHT = 120      # ESP32 QQVGA 高度
TARGET_FPS = 5          # 目标帧率
FRAME_INTERVAL = 1.0 / TARGET_FPS  # 200ms 每帧


@dataclass
class DowngradedFrame:
    """降级后的帧数据"""
    data: np.ndarray          # 160×120 uint8 灰度图
    timestamp: float          # 时间戳
    frame_id: int             # 帧序号

    @property
    def memory_bytes(self) -> int:
        """返回此帧占用的内存（字节）"""
        return self.data.nbytes  # 应该是 19200 字节


class VisionDowngrader:
    """
    视觉降级器 - 模拟 ESP32-S3 摄像头输入

    职责：
    1. 打开摄像头
    2. 强制转换为灰度
    3. 强制降分辨率到 160×120
    4. 强制限制帧率为 5 FPS
    """

    def __init__(self, camera_id: int = 0):
        self.camera_id = camera_id
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_id = 0
        self.last_frame_time = 0.0

    def open(self) -> bool:
        """打开摄像头"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print("[Vision] 错误：无法打开摄像头")
            return False

        # 设置摄像头分辨率（尽量低以减少传输开销）
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

        print(f"[Vision] 摄像头已打开")
        print(f"[Vision] 输出约束: {FRAME_WIDTH}×{FRAME_HEIGHT} 灰度 @ {TARGET_FPS} FPS")
        print(f"[Vision] 单帧内存: {FRAME_WIDTH * FRAME_HEIGHT} 字节 (~19KB)")
        return True

    def close(self):
        """关闭摄像头"""
        if self.cap:
            self.cap.release()
            self.cap = None
        print("[Vision] 摄像头已关闭")

    def read_frame(self) -> Optional[DowngradedFrame]:
        """
        读取并降级一帧

        降级流程（模拟 ESP32 DMA + 图像处理）：
        1. 从摄像头读取原始帧
        2. 转换为灰度（ESP32 可直接配置 OV2640 输出灰度）
        3. 缩放到 160×120（ESP32 可配置 OV2640 输出 QQVGA）
        4. 帧率限制（模拟 CPU 处理瓶颈）
        """
        if not self.cap or not self.cap.isOpened():
            return None

        # === 帧率限制 ===
        current_time = time.time()
        elapsed = current_time - self.last_frame_time
        if elapsed < FRAME_INTERVAL:
            # 还没到下一帧时间，等待
            time.sleep(FRAME_INTERVAL - elapsed)
            current_time = time.time()

        self.last_frame_time = current_time

        # === 读取原始帧 ===
        ret, frame = self.cap.read()
        if not ret:
            return None

        # === 灰度转换 ===
        # ESP32: OV2640 可直接输出 Y8 灰度格式
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # === 分辨率降级 ===
        # ESP32: OV2640 可直接输出 QQVGA (160×120)
        # 这里用 INTER_AREA 模拟硬件下采样
        downgraded = cv2.resize(
            gray,
            (FRAME_WIDTH, FRAME_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        self.frame_id += 1

        return DowngradedFrame(
            data=downgraded,
            timestamp=current_time,
            frame_id=self.frame_id
        )

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("视觉降级模块测试")
    print("按 Ctrl+C 退出")
    print("=" * 50)

    with VisionDowngrader() as vision:
        try:
            frame_count = 0
            start_time = time.time()

            while True:
                frame = vision.read_frame()
                if frame is None:
                    continue

                frame_count += 1
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed if elapsed > 0 else 0

                # 打印帧信息
                print(f"[帧 {frame.frame_id:04d}] "
                      f"尺寸: {frame.data.shape} | "
                      f"内存: {frame.memory_bytes} B | "
                      f"实际FPS: {actual_fps:.1f}")

        except KeyboardInterrupt:
            print("\n测试结束")
