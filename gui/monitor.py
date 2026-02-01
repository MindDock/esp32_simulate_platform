"""
Seedling AI Pet 桌面监控界面
低延迟实时可视化工具，用于调试ESP32性能
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk
import time
from typing import Optional, List, Tuple
from dataclasses import dataclass
from collections import deque

# 导入项目模块
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fsm.state_machine import PetState, StateOutput
from events.event_bus import EventType


@dataclass
class PerformanceMetrics:
    """性能指标"""
    fps: float = 0.0
    frame_latency_ms: float = 0.0  # 帧采集延迟
    motion_detect_ms: float = 0.0  # 运动检测耗时
    motion_cnn_ms: float = 0.0     # 运动CNN耗时
    audio_analyze_ms: float = 0.0  # 音频分析耗时
    audio_cnn_ms: float = 0.0      # 音频CNN耗时
    total_process_ms: float = 0.0  # 总处理时间
    sram_usage_bytes: int = 0      # SRAM使用量
    audio_buffer_bytes: int = 0    # 音频缓冲区


@dataclass
class VisualizationData:
    """可视化数据包"""
    # 视觉数据
    frame: Optional[np.ndarray] = None  # 当前帧 (H, W)
    motion_mask: Optional[np.ndarray] = None  # 运动掩码
    motion_strength: float = 0.0

    # 音频数据
    audio_waveform: Optional[np.ndarray] = None  # 音频波形
    audio_spectrum: Optional[np.ndarray] = None  # 频谱
    audio_rms: float = 0.0

    # 状态数据
    current_state: Optional[PetState] = None
    state_output: Optional[StateOutput] = None

    # 事件列表 (timestamp, event_type)
    recent_events: List[Tuple[float, EventType]] = None

    # 性能指标
    metrics: PerformanceMetrics = None

    def __post_init__(self):
        if self.recent_events is None:
            self.recent_events = []
        if self.metrics is None:
            self.metrics = PerformanceMetrics()


class SeedlingMonitorGUI:
    """Seedling 监控GUI主窗口"""

    def __init__(self, title="Seedling AI Pet Monitor", update_rate_ms=50):
        """
        Args:
            title: 窗口标题
            update_rate_ms: GUI刷新率（毫秒），默认50ms = 20 FPS
        """
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("1200x800")
        self.root.configure(bg='#1e1e1e')  # 深色背景

        self.update_rate_ms = update_rate_ms
        self.data = VisualizationData()
        self.running = False

        # 事件历史缓冲（最多显示10个）
        self.event_history = deque(maxlen=10)

        # FPS计算
        self.fps_counter = deque(maxlen=30)
        self.last_update_time = time.time()

        # 构建界面
        self._build_ui()

    def _build_ui(self):
        """构建UI布局"""
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg='#2d2d2d', height=50)
        title_frame.pack(fill=tk.X, padx=5, pady=5)

        title_label = tk.Label(
            title_frame,
            text="🐾 Seedling AI Pet Monitor",
            font=('Arial', 16, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff'
        )
        title_label.pack(side=tk.LEFT, padx=10, pady=10)

        # 主内容区域（左右分栏）
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 左侧：摄像头画面
        left_frame = tk.Frame(main_frame, bg='#2d2d2d', width=400)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5)

        # 右侧：状态和指标
        right_frame = tk.Frame(main_frame, bg='#2d2d2d')
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        # === 左侧：摄像头画面 ===
        camera_label = tk.Label(
            left_frame,
            text="📷 摄像头 + 运动检测",
            font=('Arial', 12, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff'
        )
        camera_label.pack(pady=5)

        # 画面显示区域（放大4倍：160×120 → 640×480）
        self.video_canvas = tk.Canvas(
            left_frame,
            width=640,
            height=480,
            bg='#000000',
            highlightthickness=0
        )
        self.video_canvas.pack(pady=5)

        # === 右侧上部：状态信息 ===
        state_frame = tk.LabelFrame(
            right_frame,
            text="状态信息",
            font=('Arial', 11, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff',
            borderwidth=2,
            relief=tk.GROOVE
        )
        state_frame.pack(fill=tk.X, pady=5, padx=5)

        # 状态显示
        self.state_label = tk.Label(
            state_frame,
            text="状态: IDLE",
            font=('Arial', 14, 'bold'),
            bg='#2d2d2d',
            fg='#cccccc',
            anchor='w'
        )
        self.state_label.pack(fill=tk.X, padx=10, pady=5)

        self.emoji_label = tk.Label(
            state_frame,
            text="表情: (-_-)",
            font=('Arial', 20),
            bg='#2d2d2d',
            fg='#cccccc',
            anchor='w'
        )
        self.emoji_label.pack(fill=tk.X, padx=10, pady=5)

        # 传感器强度条
        sensor_frame = tk.Frame(state_frame, bg='#2d2d2d')
        sensor_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(
            sensor_frame,
            text="运动强度:",
            font=('Arial', 10),
            bg='#2d2d2d',
            fg='#aaaaaa',
            width=12,
            anchor='w'
        ).grid(row=0, column=0, sticky='w')

        self.motion_bar = ttk.Progressbar(
            sensor_frame,
            length=300,
            mode='determinate',
            style='Motion.Horizontal.TProgressbar'
        )
        self.motion_bar.grid(row=0, column=1, padx=5)
        self.motion_value_label = tk.Label(
            sensor_frame,
            text="0%",
            font=('Arial', 10),
            bg='#2d2d2d',
            fg='#aaaaaa',
            width=5
        )
        self.motion_value_label.grid(row=0, column=2)

        tk.Label(
            sensor_frame,
            text="音频能量:",
            font=('Arial', 10),
            bg='#2d2d2d',
            fg='#aaaaaa',
            width=12,
            anchor='w'
        ).grid(row=1, column=0, sticky='w')

        self.audio_bar = ttk.Progressbar(
            sensor_frame,
            length=300,
            mode='determinate',
            style='Audio.Horizontal.TProgressbar'
        )
        self.audio_bar.grid(row=1, column=1, padx=5, pady=5)
        self.audio_value_label = tk.Label(
            sensor_frame,
            text="0%",
            font=('Arial', 10),
            bg='#2d2d2d',
            fg='#aaaaaa',
            width=5
        )
        self.audio_value_label.grid(row=1, column=2)

        # === 事件列表 ===
        event_frame = tk.LabelFrame(
            right_frame,
            text="最近事件",
            font=('Arial', 11, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff',
            borderwidth=2,
            relief=tk.GROOVE
        )
        event_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

        # 使用Text组件显示事件
        self.event_text = tk.Text(
            event_frame,
            height=8,
            bg='#1a1a1a',
            fg='#00ff00',
            font=('Courier', 10),
            borderwidth=0,
            highlightthickness=0
        )
        self.event_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # === 音频可视化区域 ===
        audio_viz_frame = tk.LabelFrame(
            right_frame,
            text="音频可视化",
            font=('Arial', 11, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff',
            borderwidth=2,
            relief=tk.GROOVE
        )
        audio_viz_frame.pack(fill=tk.BOTH, expand=True, pady=5, padx=5)

        # 波形图
        waveform_label = tk.Label(
            audio_viz_frame,
            text="波形",
            font=('Arial', 9),
            bg='#2d2d2d',
            fg='#aaaaaa'
        )
        waveform_label.pack(pady=2)

        self.waveform_canvas = tk.Canvas(
            audio_viz_frame,
            width=500,
            height=80,
            bg='#000000',
            highlightthickness=0
        )
        self.waveform_canvas.pack(pady=2)

        # 频谱图
        spectrum_label = tk.Label(
            audio_viz_frame,
            text="频谱",
            font=('Arial', 9),
            bg='#2d2d2d',
            fg='#aaaaaa'
        )
        spectrum_label.pack(pady=2)

        self.spectrum_canvas = tk.Canvas(
            audio_viz_frame,
            width=500,
            height=80,
            bg='#000000',
            highlightthickness=0
        )
        self.spectrum_canvas.pack(pady=2)

        # === 底部：性能指标 ===
        perf_frame = tk.Frame(self.root, bg='#2d2d2d', height=80)
        perf_frame.pack(fill=tk.X, padx=5, pady=5)

        perf_title = tk.Label(
            perf_frame,
            text="⚡ 性能指标 (实时)",
            font=('Arial', 11, 'bold'),
            bg='#2d2d2d',
            fg='#ffffff'
        )
        perf_title.pack(pady=5)

        # 性能指标网格
        metrics_grid = tk.Frame(perf_frame, bg='#2d2d2d')
        metrics_grid.pack(pady=5)

        self.perf_labels = {}
        metrics_config = [
            ("FPS", 0, 0),
            ("帧延迟", 0, 1),
            ("运动检测", 0, 2),
            ("运动CNN", 0, 3),
            ("音频分析", 1, 0),
            ("音频CNN", 1, 1),
            ("总处理", 1, 2),
            ("SRAM", 1, 3),
        ]

        for name, row, col in metrics_config:
            frame = tk.Frame(metrics_grid, bg='#1a1a1a', borderwidth=1, relief=tk.SOLID)
            frame.grid(row=row, column=col, padx=5, pady=5, sticky='ew')

            tk.Label(
                frame,
                text=name,
                font=('Arial', 9),
                bg='#1a1a1a',
                fg='#888888',
                width=10
            ).pack()

            value_label = tk.Label(
                frame,
                text="--",
                font=('Arial', 11, 'bold'),
                bg='#1a1a1a',
                fg='#00ff00',
                width=10
            )
            value_label.pack()
            self.perf_labels[name] = value_label

        # 配置样式
        style = ttk.Style()
        style.theme_use('default')
        style.configure(
            'Motion.Horizontal.TProgressbar',
            background='#ff6b6b',
            troughcolor='#3a3a3a',
            borderwidth=0
        )
        style.configure(
            'Audio.Horizontal.TProgressbar',
            background='#4ecdc4',
            troughcolor='#3a3a3a',
            borderwidth=0
        )

    def update_data(self, data: VisualizationData):
        """更新可视化数据（线程安全）"""
        self.data = data

        # 更新事件历史（直接使用最新的事件列表）
        if data.recent_events:
            # 合并新旧事件，去重并保留最近的
            all_events = list(self.event_history) + list(data.recent_events)
            # 按时间戳排序并去重
            seen = set()
            unique_events = []
            for timestamp, event_type in sorted(all_events, key=lambda x: x[0]):
                key = (timestamp, event_type)
                if key not in seen:
                    seen.add(key)
                    unique_events.append((timestamp, event_type))
            # 只保留最近10个
            self.event_history = unique_events[-10:]

    def _update_gui(self):
        """GUI刷新循环（在主线程中调用）"""
        if not self.running:
            return

        # 计算GUI刷新FPS
        current_time = time.time()
        dt = current_time - self.last_update_time
        if dt > 0:
            self.fps_counter.append(1.0 / dt)
        self.last_update_time = current_time

        # 更新各个组件
        self._update_video()
        self._update_state()
        self._update_events()
        self._update_audio_viz()
        self._update_performance()

        # 继续循环
        self.root.after(self.update_rate_ms, self._update_gui)

    def _update_video(self):
        """更新摄像头画面"""
        if self.data.frame is None:
            return

        frame = self.data.frame.copy()

        # 如果有运动掩码，叠加显示
        if self.data.motion_mask is not None:
            # 转换为RGB（红色叠加）
            frame_rgb = np.stack([frame, frame, frame], axis=-1)
            motion_overlay = self.data.motion_mask > 0
            frame_rgb[motion_overlay, 0] = np.minimum(
                255,
                frame_rgb[motion_overlay, 0] + 100
            )
            frame = frame_rgb
        else:
            # 灰度转RGB
            frame = np.stack([frame, frame, frame], axis=-1)

        # 放大4倍 (160×120 → 640×480)
        frame_large = np.repeat(np.repeat(frame, 4, axis=0), 4, axis=1)

        # 转换为PIL Image
        img = Image.fromarray(frame_large.astype(np.uint8))
        img_tk = ImageTk.PhotoImage(image=img)

        # 更新Canvas
        self.video_canvas.delete("all")
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        self.video_canvas.image = img_tk  # 保持引用

    def _update_state(self):
        """更新状态信息"""
        if self.data.current_state is None:
            return

        state = self.data.current_state
        output = self.data.state_output

        # 状态名称
        self.state_label.config(text=f"状态: {state.name}")

        # 表情和颜色
        if output:
            expression = output.expression
            color = output.led_color
            color_hex = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
            self.emoji_label.config(
                text=f"表情: {expression}",
                fg=color_hex
            )

        # 运动强度条
        motion_pct = int(self.data.motion_strength * 100)
        self.motion_bar['value'] = motion_pct
        self.motion_value_label.config(text=f"{motion_pct}%")

        # 音频能量条
        # RMS范围：0-200(静音), 200-2000(正常), 2000-10000(大声)
        # 使用分段线性归一化到0-100%
        rms = self.data.audio_rms
        if rms < 200:
            # 静音区：0-200 → 0-10%
            audio_pct = int(rms / 20)
        elif rms < 2000:
            # 正常区：200-2000 → 10-60%
            audio_pct = 10 + int((rms - 200) / 36)
        else:
            # 大声区：2000-10000 → 60-100%
            audio_pct = 60 + min(40, int((rms - 2000) / 200))

        self.audio_bar['value'] = audio_pct
        self.audio_value_label.config(text=f"{audio_pct}%")

    def _update_events(self):
        """更新事件列表"""
        self.event_text.delete(1.0, tk.END)

        # 倒序显示（最新的在上面）
        for timestamp, event_type in reversed(list(self.event_history)):
            # 格式化时间戳
            time_str = time.strftime("%H:%M:%S", time.localtime(timestamp))
            event_name = event_type.name

            # 事件图标
            icon = "●"
            if "MOTION" in event_name:
                color = "#ff6b6b"
            elif "SOUND" in event_name or "VOICE" in event_name:
                color = "#4ecdc4"
            elif "TOUCH" in event_name:
                color = "#ffd93d"
            else:
                color = "#95e1d3"

            self.event_text.insert(tk.END, f"{icon} ", color)
            self.event_text.insert(tk.END, f"{time_str} ", "time")
            self.event_text.insert(tk.END, f"{event_name}\n", "event")

        # 配置标签颜色
        self.event_text.tag_config("time", foreground="#888888")
        self.event_text.tag_config("event", foreground="#00ff00")

    def _update_audio_viz(self):
        """更新音频可视化"""
        # 波形图
        if self.data.audio_waveform is not None:
            self._draw_waveform(self.data.audio_waveform)

        # 频谱图
        if self.data.audio_spectrum is not None:
            self._draw_spectrum(self.data.audio_spectrum)

    def _draw_waveform(self, waveform: np.ndarray):
        """绘制音频波形"""
        canvas = self.waveform_canvas
        canvas.delete("all")

        width = canvas.winfo_width() or 500
        height = canvas.winfo_height() or 80

        # 归一化波形
        if len(waveform) > 0:
            waveform = waveform / (np.max(np.abs(waveform)) + 1e-6)
            waveform = waveform * (height / 2 - 5)

            # 采样点（最多显示width个点）
            step = max(1, len(waveform) // width)
            samples = waveform[::step]

            # 绘制
            points = []
            for i, val in enumerate(samples):
                x = i * (width / len(samples))
                y = height / 2 - val
                points.append((x, y))

            if len(points) > 1:
                canvas.create_line(points, fill='#00ff00', width=1)

        # 中线
        canvas.create_line(0, height/2, width, height/2, fill='#333333', dash=(2, 4))

    def _draw_spectrum(self, spectrum: np.ndarray):
        """绘制频谱图"""
        canvas = self.spectrum_canvas
        canvas.delete("all")

        width = canvas.winfo_width() or 500
        height = canvas.winfo_height() or 80

        if len(spectrum) > 0:
            # 归一化
            spectrum = spectrum / (np.max(spectrum) + 1e-6)

            # 绘制条形
            bar_width = width / len(spectrum)
            for i, val in enumerate(spectrum):
                x = i * bar_width
                bar_height = val * height

                # 颜色渐变（低频蓝色 → 高频红色）
                color_ratio = i / len(spectrum)
                r = int(255 * color_ratio)
                b = int(255 * (1 - color_ratio))
                color = f"#{r:02x}00{b:02x}"

                canvas.create_rectangle(
                    x, height,
                    x + bar_width - 1, height - bar_height,
                    fill=color,
                    outline=''
                )

    def _update_performance(self):
        """更新性能指标"""
        m = self.data.metrics

        # 计算GUI FPS
        gui_fps = np.mean(self.fps_counter) if self.fps_counter else 0.0

        self.perf_labels["FPS"].config(text=f"{m.fps:.1f}")
        self.perf_labels["帧延迟"].config(text=f"{m.frame_latency_ms:.0f}ms")
        self.perf_labels["运动检测"].config(text=f"{m.motion_detect_ms:.0f}ms")
        self.perf_labels["运动CNN"].config(text=f"{m.motion_cnn_ms:.0f}ms" if m.motion_cnn_ms > 0 else "--")
        self.perf_labels["音频分析"].config(text=f"{m.audio_analyze_ms:.0f}ms")
        self.perf_labels["音频CNN"].config(text=f"{m.audio_cnn_ms:.0f}ms" if m.audio_cnn_ms > 0 else "--")
        self.perf_labels["总处理"].config(text=f"{m.total_process_ms:.0f}ms")

        # SRAM使用
        sram_kb = m.sram_usage_bytes / 1024
        sram_pct = (m.sram_usage_bytes / (512 * 1024)) * 100
        self.perf_labels["SRAM"].config(text=f"{sram_kb:.1f}KB ({sram_pct:.0f}%)")

    def start(self):
        """启动GUI"""
        self.running = True
        self._update_gui()
        self.root.mainloop()

    def stop(self):
        """停止GUI"""
        self.running = False
        self.root.quit()


if __name__ == "__main__":
    # 测试GUI
    gui = SeedlingMonitorGUI()

    # 模拟数据更新
    def simulate_data():
        import random

        # 模拟帧
        frame = np.random.randint(0, 255, (120, 160), dtype=np.uint8)
        motion_mask = np.random.randint(0, 2, (120, 160), dtype=np.uint8) * 255

        # 模拟音频
        waveform = np.sin(np.linspace(0, 10*np.pi, 1600)) * 0.5
        spectrum = np.random.rand(20) * 100

        # 模拟状态
        from fsm.state_machine import PetState, StateOutput
        state = random.choice(list(PetState))
        output = StateOutput(
            expression="(^_^)",
            led_color=(0, 255, 0),
            sound=None
        )

        # 模拟事件
        from events.event_bus import EventType
        events = [(time.time(), random.choice(list(EventType)))]

        # 性能指标
        metrics = PerformanceMetrics(
            fps=5.0,
            frame_latency_ms=200,
            motion_detect_ms=random.randint(3, 8),
            motion_cnn_ms=random.randint(25, 35),
            audio_analyze_ms=random.randint(15, 25),
            audio_cnn_ms=random.randint(60, 80),
            total_process_ms=random.randint(40, 60),
            sram_usage_bytes=50 * 1024
        )

        data = VisualizationData(
            frame=frame,
            motion_mask=motion_mask,
            motion_strength=random.random(),
            audio_waveform=waveform,
            audio_spectrum=spectrum,
            audio_rms=random.random() * 0.3,
            current_state=state,
            state_output=output,
            recent_events=events,
            metrics=metrics
        )

        gui.update_data(data)

        if gui.running:
            gui.root.after(200, simulate_data)

    gui.root.after(500, simulate_data)
    gui.start()
