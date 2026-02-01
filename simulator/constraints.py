"""
ESP32-S3 硬件约束模拟器

精确模拟 ESP32-S3 的硬件限制，确保 Python 原型行为与真实硬件一致。

使用方法：
    from simulator.constraints import ESP32S3, enforce_constraints

    # 全局启用约束检查
    ESP32S3.enable_strict_mode()

    # 检查内存使用
    ESP32S3.check_memory_allocation(size=50000, memory_type='sram')

    # 模拟处理延迟
    ESP32S3.simulate_processing_delay(operation='cnn_inference')
"""

import time
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Callable
from enum import Enum
import warnings


class MemoryType(Enum):
    SRAM = "sram"
    PSRAM = "psram"
    FLASH = "flash"


@dataclass
class ESP32S3Specs:
    """ESP32-S3 硬件规格"""

    # CPU
    cpu_freq_mhz: int = 240
    cores: int = 2

    # 内存
    sram_bytes: int = 512 * 1024          # 512 KB
    psram_bytes: int = 8 * 1024 * 1024    # 8 MB (N8R8 版本)
    flash_bytes: int = 8 * 1024 * 1024    # 8 MB

    # 实际可用（扣除系统开销）
    sram_available: int = 400 * 1024      # ~400 KB 可用
    psram_available: int = 7 * 1024 * 1024  # ~7 MB 可用

    # 摄像头
    camera_max_resolution: tuple = (1600, 1200)  # UXGA
    camera_qqvga: tuple = (160, 120)
    camera_max_fps_qqvga: int = 15
    camera_target_fps: int = 5

    # 音频
    i2s_max_sample_rate: int = 48000
    i2s_target_sample_rate: int = 16000
    i2s_bits_per_sample: int = 16

    # 模型
    model_max_size_bytes: int = 60 * 1024  # 60 KB
    tflite_arena_size: int = 20 * 1024     # 20 KB 推理工作区

    # 时序
    min_inference_time_ms: float = 20.0    # 最小推理延迟
    frame_interval_ms: float = 200.0       # 5 FPS = 200ms


# 全局规格实例
SPECS = ESP32S3Specs()


class MemoryTracker:
    """内存使用追踪器"""

    def __init__(self):
        self.allocations: Dict[str, Dict] = {}
        self.sram_used = 0
        self.psram_used = 0
        self.flash_used = 0
        self._lock = threading.Lock()

    def allocate(self, name: str, size: int, memory_type: MemoryType) -> bool:
        """分配内存"""
        with self._lock:
            if memory_type == MemoryType.SRAM:
                if self.sram_used + size > SPECS.sram_available:
                    raise MemoryError(
                        f"SRAM 溢出: 请求 {size} 字节, "
                        f"已用 {self.sram_used}/{SPECS.sram_available} 字节"
                    )
                self.sram_used += size

            elif memory_type == MemoryType.PSRAM:
                if self.psram_used + size > SPECS.psram_available:
                    raise MemoryError(
                        f"PSRAM 溢出: 请求 {size} 字节, "
                        f"已用 {self.psram_used}/{SPECS.psram_available} 字节"
                    )
                self.psram_used += size

            elif memory_type == MemoryType.FLASH:
                if self.flash_used + size > SPECS.flash_bytes:
                    raise MemoryError(
                        f"Flash 溢出: 请求 {size} 字节, "
                        f"已用 {self.flash_used}/{SPECS.flash_bytes} 字节"
                    )
                self.flash_used += size

            self.allocations[name] = {
                'size': size,
                'type': memory_type,
            }
            return True

    def free(self, name: str):
        """释放内存"""
        with self._lock:
            if name not in self.allocations:
                return

            alloc = self.allocations[name]
            if alloc['type'] == MemoryType.SRAM:
                self.sram_used -= alloc['size']
            elif alloc['type'] == MemoryType.PSRAM:
                self.psram_used -= alloc['size']
            elif alloc['type'] == MemoryType.FLASH:
                self.flash_used -= alloc['size']

            del self.allocations[name]

    def report(self) -> str:
        """生成内存使用报告"""
        lines = [
            "=" * 60,
            "ESP32-S3 内存使用报告",
            "=" * 60,
            "",
            f"SRAM:  {self.sram_used:,} / {SPECS.sram_available:,} 字节 "
            f"({self.sram_used/SPECS.sram_available*100:.1f}%)",
            f"PSRAM: {self.psram_used:,} / {SPECS.psram_available:,} 字节 "
            f"({self.psram_used/SPECS.psram_available*100:.1f}%)",
            f"Flash: {self.flash_used:,} / {SPECS.flash_bytes:,} 字节 "
            f"({self.flash_used/SPECS.flash_bytes*100:.1f}%)",
            "",
            "分配详情:",
        ]

        for name, alloc in self.allocations.items():
            lines.append(f"  {name:30s}: {alloc['size']:>8,} B ({alloc['type'].value})")

        lines.append("=" * 60)
        return "\n".join(lines)


class TimingSimulator:
    """时序模拟器"""

    # 各操作的典型耗时（毫秒）
    OPERATION_TIMES = {
        # 摄像头
        'camera_capture': 10.0,
        'camera_jpeg_decode': 5.0,
        'image_resize': 3.0,
        'grayscale_convert': 2.0,

        # 音频
        'i2s_read_100ms': 1.0,  # DMA 传输，几乎不占 CPU
        'fft_256': 2.0,
        'mel_filter': 1.5,

        # CNN 推理
        'cnn_inference_small': 25.0,   # 小模型（<2K 参数）
        'cnn_inference_medium': 40.0,  # 中模型（2K-10K 参数）
        'cnn_inference_large': 80.0,   # 大模型（>10K 参数）

        # 帧差法
        'frame_diff': 5.0,
        'threshold_count': 3.0,

        # 通信
        'i2c_write_128bytes': 2.0,
        'spi_write_1kb': 1.0,

        # 其他
        'gpio_toggle': 0.001,
        'adc_read': 0.05,
    }

    @classmethod
    def simulate(cls, operation: str, blocking: bool = True) -> float:
        """
        模拟操作延迟

        参数:
            operation: 操作名称
            blocking: 是否阻塞等待

        返回:
            实际延迟时间（毫秒）
        """
        if operation not in cls.OPERATION_TIMES:
            warnings.warn(f"未知操作: {operation}，使用默认延迟 1ms")
            delay_ms = 1.0
        else:
            delay_ms = cls.OPERATION_TIMES[operation]

        if blocking:
            time.sleep(delay_ms / 1000.0)

        return delay_ms

    @classmethod
    def enforce_min_delay(cls, start_time: float, min_delay_ms: float):
        """确保最小延迟"""
        elapsed_ms = (time.time() - start_time) * 1000
        if elapsed_ms < min_delay_ms:
            time.sleep((min_delay_ms - elapsed_ms) / 1000.0)


class ESP32S3:
    """ESP32-S3 模拟器主类"""

    _strict_mode = False
    _memory_tracker = MemoryTracker()
    _timing_simulator = TimingSimulator()

    # 预定义的内存分配（模拟系统启动后的状态）
    SYSTEM_ALLOCATIONS = {
        'freertos_heap': (80 * 1024, MemoryType.SRAM),
        'wifi_stack': (60 * 1024, MemoryType.SRAM),  # 如果启用 WiFi
        'camera_driver': (5 * 1024, MemoryType.SRAM),
        'i2s_driver': (2 * 1024, MemoryType.SRAM),
    }

    @classmethod
    def enable_strict_mode(cls, include_wifi: bool = False):
        """
        启用严格模式

        在严格模式下：
        - 所有内存分配都会被检查
        - 操作会模拟真实延迟
        - 超出限制会抛出异常
        """
        cls._strict_mode = True
        cls._memory_tracker = MemoryTracker()

        # 预分配系统内存
        for name, (size, mem_type) in cls.SYSTEM_ALLOCATIONS.items():
            if name == 'wifi_stack' and not include_wifi:
                continue
            cls._memory_tracker.allocate(name, size, mem_type)

        print("[ESP32S3] 严格模式已启用")
        print(cls._memory_tracker.report())

    @classmethod
    def disable_strict_mode(cls):
        """禁用严格模式"""
        cls._strict_mode = False
        print("[ESP32S3] 严格模式已禁用")

    @classmethod
    def is_strict_mode(cls) -> bool:
        return cls._strict_mode

    @classmethod
    def allocate_memory(
        cls,
        name: str,
        size: int,
        memory_type: MemoryType = MemoryType.SRAM
    ) -> bool:
        """分配内存"""
        if not cls._strict_mode:
            return True
        return cls._memory_tracker.allocate(name, size, memory_type)

    @classmethod
    def free_memory(cls, name: str):
        """释放内存"""
        if cls._strict_mode:
            cls._memory_tracker.free(name)

    @classmethod
    def check_model_size(cls, model_bytes: int, model_name: str = "model"):
        """检查模型大小是否符合限制"""
        if model_bytes > SPECS.model_max_size_bytes:
            raise ValueError(
                f"模型 '{model_name}' 大小 ({model_bytes/1024:.1f}KB) "
                f"超过限制 ({SPECS.model_max_size_bytes/1024:.1f}KB)"
            )

        if cls._strict_mode:
            cls._memory_tracker.allocate(
                f"model_{model_name}",
                model_bytes,
                MemoryType.FLASH
            )

        return True

    @classmethod
    def simulate_delay(cls, operation: str) -> float:
        """模拟操作延迟"""
        if cls._strict_mode:
            return cls._timing_simulator.simulate(operation)
        return 0.0

    @classmethod
    def enforce_frame_rate(cls, last_frame_time: float) -> float:
        """
        强制帧率限制

        返回:
            当前时间戳
        """
        if cls._strict_mode:
            cls._timing_simulator.enforce_min_delay(
                last_frame_time,
                SPECS.frame_interval_ms
            )
        return time.time()

    @classmethod
    def get_memory_report(cls) -> str:
        """获取内存使用报告"""
        return cls._memory_tracker.report()

    @classmethod
    def get_available_sram(cls) -> int:
        """获取可用 SRAM"""
        return SPECS.sram_available - cls._memory_tracker.sram_used

    @classmethod
    def get_available_psram(cls) -> int:
        """获取可用 PSRAM"""
        return SPECS.psram_available - cls._memory_tracker.psram_used


# ==================== 装饰器 ====================


def enforce_constraints(
    sram_bytes: int = 0,
    psram_bytes: int = 0,
    min_delay_ms: float = 0,
    operation: str = None
):
    """
    约束检查装饰器

    用法:
        @enforce_constraints(sram_bytes=1024, min_delay_ms=20)
        def my_function():
            ...
    """
    def decorator(func: Callable):
        def wrapper(*args, **kwargs):
            start_time = time.time()

            # 检查内存
            if ESP32S3.is_strict_mode():
                if sram_bytes > 0:
                    if sram_bytes > ESP32S3.get_available_sram():
                        raise MemoryError(
                            f"{func.__name__}: SRAM 不足，需要 {sram_bytes} 字节"
                        )

                if psram_bytes > 0:
                    if psram_bytes > ESP32S3.get_available_psram():
                        raise MemoryError(
                            f"{func.__name__}: PSRAM 不足，需要 {psram_bytes} 字节"
                        )

            # 执行函数
            result = func(*args, **kwargs)

            # 模拟延迟
            if ESP32S3.is_strict_mode():
                if operation:
                    TimingSimulator.simulate(operation, blocking=True)
                elif min_delay_ms > 0:
                    TimingSimulator.enforce_min_delay(start_time, min_delay_ms)

            return result
        return wrapper
    return decorator


# ==================== 测试 ====================


if __name__ == "__main__":
    print("ESP32-S3 约束模拟器测试")
    print("=" * 60)

    # 启用严格模式
    ESP32S3.enable_strict_mode(include_wifi=False)

    # 测试内存分配
    print("\n测试内存分配...")
    ESP32S3.allocate_memory("frame_buffer_1", 160 * 120, MemoryType.SRAM)
    ESP32S3.allocate_memory("frame_buffer_2", 160 * 120, MemoryType.SRAM)
    ESP32S3.allocate_memory("audio_buffer", 96 * 1024, MemoryType.PSRAM)

    # 测试模型大小检查
    print("\n测试模型大小检查...")
    try:
        ESP32S3.check_model_size(50 * 1024, "motion_net")  # OK
        print("  50KB 模型: 通过")
    except ValueError as e:
        print(f"  错误: {e}")

    try:
        ESP32S3.check_model_size(100 * 1024, "large_model")  # 超限
    except ValueError as e:
        print(f"  100KB 模型: {e}")

    # 测试延迟模拟
    print("\n测试延迟模拟...")
    start = time.time()
    ESP32S3.simulate_delay('cnn_inference_small')
    elapsed = (time.time() - start) * 1000
    print(f"  CNN 推理延迟: {elapsed:.1f}ms")

    # 打印最终报告
    print("\n" + ESP32S3.get_memory_report())
