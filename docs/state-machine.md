# 状态机设计

## 状态定义

| 状态 | 含义 | 表情 | LED 颜色 | 触发声音 |
|------|------|------|----------|----------|
| IDLE | 空闲 | `(-_-)` | 暗灰 (50,50,50) | - |
| CURIOUS | 好奇 | `(O_O)` | 浅蓝 (100,200,255) | chirp.wav |
| LISTENING | 倾听 | `(o_o)?` | 暖黄 (255,200,100) | hmm.wav |
| ALERT | 警觉 | `(O_O)!` | 橙色 (255,150,0) | alert.wav |
| HAPPY | 开心 | `(^_^)` | 绿色 (100,255,100) | happy.wav |
| SLEEPY | 困倦 | `(-.-)zzZ` | 紫色 (100,50,150) | yawn.wav |

## 状态转换图

```
                    VOICE_DETECTED / VOICE_CLASSIFIED
            ┌─────────────────────────────────────────┐
            │                                         ▼
         ┌──────┐                              ┌───────────┐
         │ IDLE │ ←───── SILENCE ──────────────│ LISTENING │
         └──────┘                              └───────────┘
            │ ▲                                      │
   SOUND/   │ │ STOPPED                             │ MOTION_STARTED
   SMALL    │ │                                      │ LARGE_MOTION
   MOTION   │ │                                      ▼
            ▼ │                                ┌─────────┐
         ┌──────────┐                          │  HAPPY  │
         │ CURIOUS  │                          └─────────┘
         └──────────┘                               ▲
            │                                       │
   LARGE    │                    VOICE_CLASSIFIED   │
   MOTION   │                    ┌──────────────────┘
            ▼                    │
         ┌─────────┐─────────────┘
         │  ALERT  │
         └─────────┘


         任意状态 ──── SYSTEM_IDLE (10秒无事件) ────→ SLEEPY
```

## 转换规则详解

### 基础规则（帧差法触发）

```python
# IDLE 状态
IDLE + MOTION_STARTED → CURIOUS    # 看到动静，好奇
IDLE + SOUND_DETECTED → CURIOUS    # 听到声音，好奇
IDLE + VOICE_DETECTED → LISTENING  # 听到人声，倾听

# CURIOUS 状态
CURIOUS + MOTION_STOPPED → IDLE    # 没动静了，回归空闲
CURIOUS + VOICE_DETECTED → LISTENING  # 听到人声，转为倾听
CURIOUS + 持续运动 5秒 → ALERT     # 持续运动，警觉

# LISTENING 状态
LISTENING + MOTION_STARTED → HAPPY # 看到说话的人了！开心
LISTENING + SILENCE_DETECTED → IDLE # 安静了，回归空闲

# ALERT 状态
ALERT + MOTION_STOPPED → IDLE      # 没威胁了，回归空闲

# HAPPY 状态
HAPPY + MOTION_STOPPED → IDLE      # 互动结束，回归空闲

# SLEEPY 状态
SLEEPY + MOTION_STARTED → CURIOUS  # 被吵醒，好奇
SLEEPY + VOICE_DETECTED → LISTENING # 听到人声，倾听
```

### CNN 增强规则

```python
# CNN 分类比基础检测更可靠

# LARGE_MOTION（CNN 确认大幅运动）
IDLE/CURIOUS + LARGE_MOTION → ALERT    # 直接进入警觉
LISTENING + LARGE_MOTION → HAPPY       # 看到说话的人了

# SMALL_MOTION（CNN 确认小幅运动）
IDLE + SMALL_MOTION → CURIOUS          # 轻微好奇

# VOICE_CLASSIFIED（CNN 确认人声）
IDLE/CURIOUS + VOICE_CLASSIFIED → LISTENING  # 确认是人在说话
ALERT + VOICE_CLASSIFIED → HAPPY       # 不是威胁，是人！
```

## 设计理念

### 1. 层级响应

```
感知信号强度：弱 ────────────────→ 强

        SMALL_MOTION  LARGE_MOTION
             │              │
             ▼              ▼
IDLE ──→ CURIOUS ──→ ALERT ──→ HAPPY
             ▲              │
             │              │
        VOICE_DETECTED  VOICE_CLASSIFIED
```

### 2. 情感闭环

每个激活状态都有回归路径：

```
CURIOUS → IDLE (运动停止)
LISTENING → IDLE (安静)
ALERT → IDLE (运动停止)
HAPPY → IDLE (运动停止)
SLEEPY → CURIOUS/LISTENING (被唤醒)
```

### 3. 多模态融合

视觉 + 听觉 = 更丰富的状态转换：

```
只有视觉：IDLE → CURIOUS → ALERT
只有听觉：IDLE → LISTENING → IDLE
视觉+听觉：LISTENING + MOTION → HAPPY（多模态触发开心）
```

## 参数配置

```python
# state_machine.py

class PetStateMachine:
    def __init__(self):
        self.alert_threshold_sec = 5.0  # 持续运动多久进入警觉

# event_bus.py

class EventGenerator:
    def __init__(self):
        self.idle_timeout = 10.0  # 多久无事件进入困倦

        # 运动防抖
        self.motion_debouncer = Debouncer(
            on_threshold=2,   # 2 帧确认开始
            off_threshold=4   # 4 帧确认停止
        )

        # 声音防抖
        self.sound_debouncer = Debouncer(
            on_threshold=2,   # 2 块确认开始
            off_threshold=6   # 6 块确认停止
        )
```

## 扩展建议

### 添加新状态

1. 在 `PetState` 枚举中添加状态
2. 在 `STATE_OUTPUTS` 中定义输出
3. 在 `_compute_transition` 中添加转换规则

### 添加新事件

1. 在 `EventType` 枚举中添加类型
2. 在 `EventGenerator` 中添加处理方法
3. 在 `_compute_transition` 中添加响应规则

### 添加记忆/学习

```python
# 未来可以添加：
class PetStateMachine:
    def __init__(self):
        self.interaction_count = 0      # 互动次数
        self.last_happy_time = None     # 上次开心时间
        self.familiar_voice = False     # 是否熟悉的声音
```
