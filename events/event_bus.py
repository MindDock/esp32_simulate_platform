"""
事件生成层 - 将连续信号转换为离散事件

ESP32-S3 设计理念：
- 状态机不应直接处理原始传感器数据
- 事件是"发生了什么"的抽象表达
- 事件带有防抖逻辑，避免状态机频繁切换
- 事件队列简单，避免复杂的发布-订阅机制

内存占用：
- 事件结构体约 32 字节
- 无需事件队列（直接同步处理）
- 总计约 100 字节
"""

import time
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, Callable, List

# ==================== 事件类型定义 ====================


class EventType(Enum):
    """
    事件类型枚举

    设计原则：事件类型数量要少，每个事件含义要明确
    ESP32 上通常用 uint8 表示事件类型
    """
    # 视觉事件（基础）
    MOTION_STARTED = auto()    # 运动开始（从静止到运动）
    MOTION_STOPPED = auto()    # 运动停止（从运动到静止）
    MOTION_SUSTAINED = auto()  # 持续运动

    # 视觉事件（CNN 分类）
    SMALL_MOTION = auto()      # 小幅运动（手势、物体晃动）
    LARGE_MOTION = auto()      # 大幅运动（人走动、接近）

    # 听觉事件（基础）
    SOUND_DETECTED = auto()    # 检测到声音
    VOICE_DETECTED = auto()    # 检测到人声
    SILENCE_DETECTED = auto()  # 安静了

    # 听觉事件（CNN 分类）
    NOISE_DETECTED = auto()    # 环境噪音
    VOICE_CLASSIFIED = auto()  # CNN 确认是人声

    # 触觉事件（未来）
    TOUCH_STARTED = auto()     # 开始触摸
    TOUCH_ENDED = auto()       # 停止触摸

    # 系统事件
    SYSTEM_IDLE = auto()       # 系统空闲（长时间无事件）


@dataclass
class Event:
    """事件数据结构"""
    event_type: EventType      # 事件类型
    timestamp: float           # 事件发生时间
    intensity: float = 0.0     # 事件强度 (0.0-1.0)，可选
    source: str = "unknown"    # 事件来源

    def __str__(self) -> str:
        return f"[{self.source}] {self.event_type.name} (强度:{self.intensity:.2f})"


# ==================== 防抖器 ====================


class Debouncer:
    """
    事件防抖器

    ESP32 设计理念：
    - 避免传感器噪声导致事件抖动
    - 状态必须稳定 N 帧才触发事件
    - 简单的计数器实现，无复杂数据结构

    示例：
    - 连续 3 帧检测到运动 → 触发 MOTION_STARTED
    - 连续 5 帧没有运动 → 触发 MOTION_STOPPED
    """

    def __init__(self, on_threshold: int = 3, off_threshold: int = 5):
        """
        参数:
            on_threshold: 连续多少帧"有"才触发开始事件
            off_threshold: 连续多少帧"无"才触发停止事件
        """
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold

        self.current_state = False   # 当前状态（已触发）
        self.pending_state = False   # 待确认状态
        self.stable_count = 0        # 稳定计数

    def update(self, raw_state: bool) -> Optional[bool]:
        """
        更新状态，返回状态变化

        参数:
            raw_state: 原始检测结果

        返回:
            None: 无状态变化
            True: 状态变为"有"（STARTED）
            False: 状态变为"无"（STOPPED）
        """
        if raw_state == self.pending_state:
            # 状态稳定，计数增加
            self.stable_count += 1
        else:
            # 状态变化，重置计数
            self.pending_state = raw_state
            self.stable_count = 1

        # 检查是否达到阈值
        threshold = self.on_threshold if raw_state else self.off_threshold

        if self.stable_count >= threshold and self.pending_state != self.current_state:
            # 状态变化确认
            self.current_state = self.pending_state
            return self.current_state

        return None


# ==================== 事件生成器 ====================


class EventGenerator:
    """
    事件生成器 - 管理多个感知源的事件生成

    职责：
    1. 为每个感知源维护防抖器
    2. 将原始检测结果转换为事件
    3. 通知事件监听器
    """

    def __init__(self):
        # 各感知源的防抖器
        self.motion_debouncer = Debouncer(on_threshold=2, off_threshold=4)
        self.sound_debouncer = Debouncer(on_threshold=2, off_threshold=6)

        # 事件监听器
        self._listeners: List[Callable[[Event], None]] = []

        # 空闲计时
        self.last_event_time = time.time()
        self.idle_timeout = 10.0  # 10秒无事件视为空闲

        # 人声检测防抖器（独立于声音检测）
        self.voice_debouncer = Debouncer(on_threshold=3, off_threshold=5)

        # 最近事件历史（用于GUI显示）
        self.recent_events: List[tuple] = []  # [(timestamp, event_type), ...]
        self.max_recent_events = 10  # 最多保留10个

        print("[EventGenerator] 初始化")
        print(f"[EventGenerator] 运动防抖: {self.motion_debouncer.on_threshold} 帧开始, "
              f"{self.motion_debouncer.off_threshold} 帧停止")
        print(f"[EventGenerator] 声音防抖: {self.sound_debouncer.on_threshold} 帧开始, "
              f"{self.sound_debouncer.off_threshold} 帧停止")

    def add_listener(self, listener: Callable[[Event], None]):
        """添加事件监听器"""
        self._listeners.append(listener)

    def _emit(self, event: Event):
        """发送事件给所有监听器"""
        self.last_event_time = time.time()

        # 添加到最近事件历史（用于GUI显示）
        self.recent_events.append((time.time(), event.event_type))
        # 只保留最近的N个事件
        if len(self.recent_events) > self.max_recent_events:
            self.recent_events = self.recent_events[-self.max_recent_events:]

        for listener in self._listeners:
            listener(event)

    def process_motion(self, has_motion: bool, intensity: float = 0.0) -> Optional[Event]:
        """
        处理运动检测结果

        参数:
            has_motion: 是否检测到运动
            intensity: 运动强度

        返回:
            生成的事件（如果有）
        """
        state_change = self.motion_debouncer.update(has_motion)

        if state_change is None:
            return None

        if state_change:
            event = Event(
                event_type=EventType.MOTION_STARTED,
                timestamp=time.time(),
                intensity=intensity,
                source="vision"
            )
        else:
            event = Event(
                event_type=EventType.MOTION_STOPPED,
                timestamp=time.time(),
                intensity=0.0,
                source="vision"
            )

        self._emit(event)
        return event

    def process_audio(
        self,
        is_sound: bool,
        is_voice_like: bool = False,
        intensity: float = 0.0
    ) -> Optional[Event]:
        """
        处理音频分析结果

        参数:
            is_sound: 是否检测到声音（非静音）
            is_voice_like: 是否像人声
            intensity: 声音强度

        返回:
            生成的事件（如果有）
        """
        event = None

        # 声音检测状态变化
        sound_change = self.sound_debouncer.update(is_sound)
        if sound_change is not None:
            if sound_change:
                event = Event(
                    event_type=EventType.SOUND_DETECTED,
                    timestamp=time.time(),
                    intensity=intensity,
                    source="audio"
                )
            else:
                event = Event(
                    event_type=EventType.SILENCE_DETECTED,
                    timestamp=time.time(),
                    intensity=0.0,
                    source="audio"
                )
            self._emit(event)

        # 人声检测（优先级更高，可能覆盖普通声音事件）
        voice_change = self.voice_debouncer.update(is_voice_like)
        if voice_change is True:  # 检测到人声开始
            event = Event(
                event_type=EventType.VOICE_DETECTED,
                timestamp=time.time(),
                intensity=intensity,
                source="audio"
            )
            self._emit(event)

        return event

    def process_motion_class(self, motion_type: int, confidence: float) -> Optional[Event]:
        """
        处理 CNN 运动分类结果

        参数:
            motion_type: 运动类型 (0=无, 1=小幅, 2=大幅)
            confidence: 置信度

        返回:
            生成的事件（如果有）
        """
        # 只有高置信度的分类才生成事件
        if confidence < 0.6:
            return None

        event = None
        if motion_type == 1:  # SMALL_MOTION
            event = Event(
                event_type=EventType.SMALL_MOTION,
                timestamp=time.time(),
                intensity=confidence,
                source="vision_cnn"
            )
        elif motion_type == 2:  # LARGE_MOTION
            event = Event(
                event_type=EventType.LARGE_MOTION,
                timestamp=time.time(),
                intensity=confidence,
                source="vision_cnn"
            )

        if event:
            self._emit(event)
        return event

    def process_audio_class(self, audio_type: int, confidence: float) -> Optional[Event]:
        """
        处理 CNN 音频分类结果

        参数:
            audio_type: 音频类型 (0=静音, 1=噪音, 2=人声, 3=其他)
            confidence: 置信度

        返回:
            生成的事件（如果有）
        """
        if confidence < 0.6:
            return None

        event = None
        if audio_type == 1:  # NOISE
            event = Event(
                event_type=EventType.NOISE_DETECTED,
                timestamp=time.time(),
                intensity=confidence,
                source="audio_cnn"
            )
        elif audio_type == 2:  # VOICE
            event = Event(
                event_type=EventType.VOICE_CLASSIFIED,
                timestamp=time.time(),
                intensity=confidence,
                source="audio_cnn"
            )

        if event:
            self._emit(event)
        return event

    def check_idle(self) -> Optional[Event]:
        """检查是否进入空闲状态"""
        elapsed = time.time() - self.last_event_time
        if elapsed > self.idle_timeout:
            self.last_event_time = time.time()  # 重置计时
            event = Event(
                event_type=EventType.SYSTEM_IDLE,
                timestamp=time.time(),
                source="system"
            )
            self._emit(event)
            return event
        return None


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("事件系统测试")
    print("=" * 50)

    generator = EventGenerator()

    # 添加简单的打印监听器
    def print_event(event: Event):
        print(f">>> 事件触发: {event}")

    generator.add_listener(print_event)

    # 模拟运动检测序列
    test_sequence = [
        # (帧号, has_motion)
        (1, False),
        (2, False),
        (3, True),   # 开始检测到运动
        (4, True),   # 稳定 2 帧 → 触发 MOTION_STARTED
        (5, True),
        (6, False),  # 运动消失
        (7, False),
        (8, False),
        (9, False),  # 稳定 4 帧 → 触发 MOTION_STOPPED
        (10, False),
    ]

    print("\n模拟运动检测序列:")
    for frame_id, has_motion in test_sequence:
        status = "有运动" if has_motion else "无运动"
        event = generator.process_motion(has_motion, intensity=0.5 if has_motion else 0.0)
        event_str = f" → {event.event_type.name}" if event else ""
        print(f"  帧 {frame_id:2d}: {status}{event_str}")
