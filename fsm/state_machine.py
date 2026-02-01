"""
情绪/行为状态机 - AI 宠物的核心逻辑

ESP32-S3 设计理念：
- 纯规则驱动，无 LLM
- 状态数量有限（≤10 个）
- 状态转换表可以硬编码
- 内存占用极低（几百字节）

状态设计：
- IDLE: 空闲，默认状态
- CURIOUS: 好奇，检测到运动时
- ALERT: 警觉，持续高强度运动
- SLEEPY: 困倦，长时间无互动
- HAPPY: 开心（未来：被抚摸时）

输出类型：
- 表情代码（映射到 LED 矩阵或屏幕）
- LED 颜色（RGB）
- 声音播放指令
"""

import time
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, Dict, Callable
from events.event_bus import Event, EventType


# ==================== 状态定义 ====================


class PetState(Enum):
    """宠物情绪状态"""
    IDLE = auto()       # 空闲
    CURIOUS = auto()    # 好奇（视觉触发）
    LISTENING = auto()  # 倾听（人声触发）
    ALERT = auto()      # 警觉
    SLEEPY = auto()     # 困倦
    HAPPY = auto()      # 开心


@dataclass
class StateOutput:
    """状态输出 - 驱动外设"""
    expression: str     # 表情代码
    led_color: tuple    # RGB (0-255, 0-255, 0-255)
    sound: Optional[str]  # 声音文件名或 None

    def __str__(self) -> str:
        r, g, b = self.led_color
        return f"表情:{self.expression} | LED:({r},{g},{b}) | 声音:{self.sound or '无'}"


# ==================== 状态输出映射 ====================

STATE_OUTPUTS: Dict[PetState, StateOutput] = {
    PetState.IDLE: StateOutput(
        expression="(-_-)",
        led_color=(50, 50, 50),   # 暗灰色
        sound=None
    ),
    PetState.CURIOUS: StateOutput(
        expression="(O_O)",
        led_color=(100, 200, 255),  # 浅蓝色
        sound="chirp.wav"
    ),
    PetState.LISTENING: StateOutput(
        expression="(o_o)?",
        led_color=(255, 200, 100),  # 暖黄色
        sound="hmm.wav"
    ),
    PetState.ALERT: StateOutput(
        expression="(O_O)!",
        led_color=(255, 150, 0),    # 橙色
        sound="alert.wav"
    ),
    PetState.SLEEPY: StateOutput(
        expression="(-.-)zzZ",
        led_color=(100, 50, 150),   # 紫色
        sound="yawn.wav"
    ),
    PetState.HAPPY: StateOutput(
        expression="(^_^)",
        led_color=(100, 255, 100),  # 绿色
        sound="happy.wav"
    ),
}


# ==================== 状态机 ====================


class PetStateMachine:
    """
    宠物状态机

    状态转换规则：

    视觉事件：
    - IDLE/SLEEPY + MOTION_STARTED → CURIOUS
    - CURIOUS + MOTION_STOPPED → IDLE
    - CURIOUS + 持续运动 5秒 → ALERT
    - ALERT + MOTION_STOPPED → IDLE

    音频事件：
    - IDLE/SLEEPY + VOICE_DETECTED → LISTENING
    - IDLE + SOUND_DETECTED → CURIOUS（轻微好奇）
    - LISTENING + SILENCE_DETECTED → IDLE
    - LISTENING + MOTION_STARTED → HAPPY（看到说话的人）

    系统事件：
    - 任意状态 + SYSTEM_IDLE → SLEEPY
    """

    def __init__(self):
        self.state = PetState.IDLE
        self.state_enter_time = time.time()
        self.motion_start_time: Optional[float] = None

        # 参数
        self.alert_threshold_sec = 5.0  # 持续运动多久进入警觉

        print(f"[PetFSM] 初始化，初始状态: {self.state.name}")

    def process_event(self, event: Event) -> Optional[StateOutput]:
        """
        处理事件，可能触发状态转换

        参数:
            event: 输入事件

        返回:
            StateOutput: 如果状态变化，返回新状态的输出；否则返回 None
        """
        old_state = self.state
        new_state = self._compute_transition(event)

        if new_state != old_state:
            self._transition_to(new_state)
            return STATE_OUTPUTS[new_state]

        return None

    def _compute_transition(self, event: Event) -> PetState:
        """计算状态转换"""
        event_type = event.event_type

        # === SYSTEM_IDLE 事件（高优先级）===
        if event_type == EventType.SYSTEM_IDLE:
            if self.state != PetState.SLEEPY:
                return PetState.SLEEPY

        # === MOTION_STARTED 事件 ===
        if event_type == EventType.MOTION_STARTED:
            self.motion_start_time = time.time()

            # 正在倾听时看到运动 → 开心（找到说话的人了）
            if self.state == PetState.LISTENING:
                return PetState.HAPPY

            if self.state in (PetState.IDLE, PetState.SLEEPY):
                return PetState.CURIOUS

            # 已经在 CURIOUS/ALERT，检查是否升级到 ALERT
            if self.state == PetState.CURIOUS:
                if self.motion_start_time:
                    duration = time.time() - self.motion_start_time
                    if duration >= self.alert_threshold_sec:
                        return PetState.ALERT

        # === MOTION_STOPPED 事件 ===
        if event_type == EventType.MOTION_STOPPED:
            self.motion_start_time = None

            if self.state in (PetState.CURIOUS, PetState.ALERT, PetState.HAPPY):
                return PetState.IDLE

        # === VOICE_DETECTED 事件 ===
        if event_type == EventType.VOICE_DETECTED:
            if self.state in (PetState.IDLE, PetState.SLEEPY):
                return PetState.LISTENING
            # 好奇时听到人声 → 更专注地倾听
            if self.state == PetState.CURIOUS:
                return PetState.LISTENING

        # === SOUND_DETECTED 事件 ===
        if event_type == EventType.SOUND_DETECTED:
            if self.state in (PetState.IDLE, PetState.SLEEPY):
                return PetState.CURIOUS

        # === SILENCE_DETECTED 事件 ===
        if event_type == EventType.SILENCE_DETECTED:
            if self.state == PetState.LISTENING:
                return PetState.IDLE

        # === CNN 分类事件 ===

        # LARGE_MOTION: 大幅运动（CNN 确认有人接近）
        if event_type == EventType.LARGE_MOTION:
            if self.state == PetState.LISTENING:
                return PetState.HAPPY  # 看到说话的人了
            if self.state in (PetState.IDLE, PetState.SLEEPY, PetState.CURIOUS):
                return PetState.ALERT  # 直接进入警觉

        # SMALL_MOTION: 小幅运动
        if event_type == EventType.SMALL_MOTION:
            if self.state in (PetState.IDLE, PetState.SLEEPY):
                return PetState.CURIOUS

        # VOICE_CLASSIFIED: CNN 确认是人声（比 VOICE_DETECTED 更可靠）
        if event_type == EventType.VOICE_CLASSIFIED:
            if self.state in (PetState.IDLE, PetState.SLEEPY, PetState.CURIOUS):
                return PetState.LISTENING
            # 警觉时听到人声 → 开心（不是威胁，是人）
            if self.state == PetState.ALERT:
                return PetState.HAPPY

        # NOISE_DETECTED: 环境噪音（不需要特别关注）
        # 不触发状态变化，但可以防止误判人声

        return self.state  # 无转换

    def _transition_to(self, new_state: PetState):
        """执行状态转换"""
        old_state = self.state
        self.state = new_state
        self.state_enter_time = time.time()

        print(f"[PetFSM] 状态转换: {old_state.name} → {new_state.name}")

    def update(self) -> Optional[StateOutput]:
        """
        周期性更新（用于时间相关的状态转换）

        返回:
            StateOutput: 如果状态变化，返回新状态的输出
        """
        # 检查 CURIOUS → ALERT 的时间升级
        if self.state == PetState.CURIOUS and self.motion_start_time:
            duration = time.time() - self.motion_start_time
            if duration >= self.alert_threshold_sec:
                self._transition_to(PetState.ALERT)
                return STATE_OUTPUTS[PetState.ALERT]

        return None

    def get_current_output(self) -> StateOutput:
        """获取当前状态的输出"""
        return STATE_OUTPUTS[self.state]

    @property
    def state_duration(self) -> float:
        """当前状态持续时间（秒）"""
        return time.time() - self.state_enter_time


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("状态机测试")
    print("=" * 50)

    fsm = PetStateMachine()

    # 模拟事件序列
    test_events = [
        (EventType.MOTION_STARTED, "检测到运动"),
        (EventType.MOTION_STOPPED, "运动停止"),
        (EventType.SYSTEM_IDLE, "系统空闲"),
        (EventType.MOTION_STARTED, "再次检测到运动"),
    ]

    print(f"\n初始状态: {fsm.state.name}")
    print(f"初始输出: {fsm.get_current_output()}")

    for event_type, description in test_events:
        print(f"\n--- {description} ---")
        event = Event(
            event_type=event_type,
            timestamp=time.time(),
            source="test"
        )
        output = fsm.process_event(event)
        if output:
            print(f"新输出: {output}")
        print(f"当前状态: {fsm.state.name}")
