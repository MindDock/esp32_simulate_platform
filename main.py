#!/usr/bin/env python3
"""
Seedling - ESP32-S3 AI 宠物原型

模拟 ESP32-S3 在 100 元级硬件上的真实能力边界

硬件约束模拟：
- 视觉：160×120 灰度 @ 5 FPS
- 音频：16kHz 单声道，100ms 分块
- CNN 模型：视觉 ~24KB + 音频 ~32KB = ~56KB (< 60KB 限制)
- 推理延迟：≥20ms (帧差法) / ≥25ms (CNN)
- 无 GPU，无云端
- 事件驱动状态机

运行：
    python main.py

退出：
    Ctrl+C
"""

import sys
import time
import argparse
import threading
from perception.vision import VisionDowngrader
from perception.audio import AudioDowngrader
from inference.motion_detector import MotionDetector
from inference.audio_analyzer import AudioAnalyzer
from inference.motion_classifier import MotionClassifier, MotionType, MOTION_TYPE_NAMES
from inference.audio_classifier import AudioClassifier, AudioType, AUDIO_TYPE_NAMES
from events.event_bus import EventGenerator
from fsm.state_machine import PetStateMachine


class SeedlingPet:
    """
    Seedling AI 宠物主控制器

    数据流（带 CNN）：
    摄像头 → 视觉降级 → 帧差法 ──┬→ 事件生成 → 状态机 → 输出
                    └→ CNN 分类 ─┤
    麦克风 → 音频降级 → 能量分析 ─┤
                    └→ CNN 分类 ─┘

    内存预算（模拟 ESP32-S3 512KB SRAM）：
    - 视觉缓冲: 38.4KB + CNN工作区 5KB = 43.4KB
    - 音频: 3.2KB + mel缓冲 0.6KB = 3.8KB
    - CNN 模型: 视觉 24KB + 音频 32KB = 56KB (放 Flash)
    - 事件+状态机: ~1KB
    - 总计 SRAM: ~48KB（在预算内）
    """

    def __init__(self, enable_audio: bool = True, enable_cnn: bool = True, enable_gui: bool = False):
        """
        参数:
            enable_audio: 是否启用音频（默认启用）
            enable_cnn: 是否启用 CNN 分类（默认启用）
            enable_gui: 是否启用GUI监控界面（默认禁用）
        """
        print("=" * 70)
        print("  Seedling - ESP32-S3 AI 宠物原型")
        print("  视觉: 160×120 灰度 @ 5 FPS")
        print("  音频: 16kHz 单声道 @ 10 块/秒")
        if enable_cnn:
            print("  CNN:  视觉分类 + 音频分类 (已启用)")
        if enable_gui:
            print("  GUI:  实时监控界面 (已启用)")
        print("=" * 70)
        print()

        self.enable_audio = enable_audio
        self.enable_cnn = enable_cnn
        self.enable_gui = enable_gui

        # 初始化各模块
        self.vision = VisionDowngrader()
        self.motion_detector = MotionDetector()

        # CNN 分类器（可选）
        if enable_cnn:
            self.motion_classifier = MotionClassifier()
            self.audio_classifier = AudioClassifier() if enable_audio else None
        else:
            self.motion_classifier = None
            self.audio_classifier = None

        # 音频模块（可选）
        if enable_audio:
            self.audio = AudioDowngrader(use_simulation=True)
            self.audio_analyzer = AudioAnalyzer()
        else:
            self.audio = None
            self.audio_analyzer = None

        self.event_generator = EventGenerator()
        self.state_machine = PetStateMachine()

        # 注册事件监听器
        self.event_generator.add_listener(self._on_event)

        # 统计
        self.frame_count = 0
        self.audio_chunk_count = 0
        self.event_count = 0
        self.cnn_inference_count = 0
        self.start_time = None

        # 最近的分析结果（用于显示）
        self.last_audio_result = None
        self.last_motion_class = None
        self.last_audio_class = None

        # GUI相关
        self.gui = None
        self.running = False  # 用于控制推理循环（GUI模式）
        if enable_gui:
            from gui.monitor import SeedlingMonitorGUI
            self.gui = SeedlingMonitorGUI(update_rate_ms=50)  # 20 FPS GUI刷新

        # 性能计时
        self.timing = {
            'frame_latency': 0.0,
            'motion_detect': 0.0,
            'motion_cnn': 0.0,
            'audio_analyze': 0.0,
            'audio_cnn': 0.0,
            'total_process': 0.0
        }

    def _on_event(self, event):
        """事件回调"""
        self.event_count += 1
        print(f"\n{'='*40}")
        print(f">>> 事件 #{self.event_count}: {event}")

        # 状态机处理事件
        output = self.state_machine.process_event(event)
        if output:
            print(f">>> 输出变化: {output}")

        print(f">>> 当前状态: {self.state_machine.state.name}")
        print(f"{'='*40}\n")

    def run(self):
        """主循环"""
        if self.enable_gui and self.gui:
            # GUI模式：推理在后台线程，GUI在主线程
            self._run_with_gui()
        else:
            # 终端模式：推理在主线程
            self._run_terminal()

    def _run_terminal(self):
        """终端模式（推理在主线程）"""
        if not self.vision.open():
            print("错误：无法打开摄像头")
            return

        if self.enable_audio and self.audio:
            self.audio.open()

        self.start_time = time.time()
        print("\n系统启动，按 Ctrl+C 退出\n")
        print("-" * 70)

        try:
            while True:
                self._process_one_frame()

        except KeyboardInterrupt:
            print("\n\n" + "=" * 70)
            print("系统关闭")
            self._print_summary()

        finally:
            self.vision.close()
            if self.audio:
                self.audio.close()

    def _run_with_gui(self):
        """GUI模式（推理在后台线程，GUI在主线程）"""
        if not self.vision.open():
            print("错误：无法打开摄像头")
            return

        if self.enable_audio and self.audio:
            self.audio.open()

        # 启动推理后台线程
        self.running = True
        inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        inference_thread.start()

        self.start_time = time.time()
        print("\n系统启动（GUI模式），关闭窗口退出\n")

        try:
            # GUI在主线程运行（Tkinter要求）
            self.gui.start()
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self.vision.close()
            if self.audio:
                self.audio.close()
            print("\n\n" + "=" * 70)
            print("系统关闭")
            self._print_summary()

    def _inference_loop(self):
        """推理后台循环（仅在GUI模式使用）"""
        while self.running:
            try:
                self._process_one_frame()
            except Exception as e:
                print(f"推理循环错误: {e}")
                import traceback
                traceback.print_exc()

    def _process_one_frame(self):
        """处理单帧（共用逻辑）"""
        loop_start = time.time()

        # === 1. 读取降级帧 ===
        frame_start = time.time()
        frame = self.vision.read_frame()
        if frame is None:
            return

        self.frame_count += 1
        self.timing['frame_latency'] = (time.time() - frame_start) * 1000

        # === 2. 运动检测（帧差法）===
        motion_start = time.time()
        motion_result = self.motion_detector.detect(frame)
        self.timing['motion_detect'] = (time.time() - motion_start) * 1000

        # === 3. 生成视觉事件（帧差法）===
        self.event_generator.process_motion(
            has_motion=motion_result.has_motion,
            intensity=motion_result.motion_intensity
        )

        # === 4. CNN 运动分类（可选）===
        if self.enable_cnn and self.motion_classifier:
            cnn_start = time.time()
            class_result = self.motion_classifier.classify(frame)
            self.last_motion_class = class_result
            self.cnn_inference_count += 1
            self.timing['motion_cnn'] = (time.time() - cnn_start) * 1000

            # 生成 CNN 分类事件
            self.event_generator.process_motion_class(
                motion_type=class_result.motion_type.value,
                confidence=class_result.confidence
            )

        # === 5. 音频处理（非阻塞）===
        if self.enable_audio and self.audio:
            self._process_audio()

        # === 6. 检查空闲 ===
        self.event_generator.check_idle()

        # === 7. 状态机周期更新 ===
        time_output = self.state_machine.update()
        if time_output and not self.enable_gui:
            print(f"\n>>> 时间触发输出: {time_output}")

        # === 8. 更新GUI或打印状态行 ===
        self.timing['total_process'] = (time.time() - loop_start) * 1000

        if self.enable_gui and self.gui:
            self._update_gui_data(frame, motion_result)
        else:
            self._print_status_line(motion_result)

    def _process_audio(self):
        """处理音频输入（非阻塞）"""
        # 尝试读取音频块（非阻塞）
        chunk = self.audio.read_chunk(timeout=0.001)
        if chunk is None:
            return

        self.audio_chunk_count += 1

        # 分析音频（能量分析）
        analyze_start = time.time()
        result = self.audio_analyzer.analyze(chunk)
        self.last_audio_result = result
        self.timing['audio_analyze'] = (time.time() - analyze_start) * 1000

        # 生成音频事件（能量分析）
        is_sound = not result.is_silence
        self.event_generator.process_audio(
            is_sound=is_sound,
            is_voice_like=result.is_voice_like,
            intensity=min(1.0, result.features.rms / 10000)
        )

        # CNN 音频分类（可选）
        if self.enable_cnn and self.audio_classifier:
            cnn_start = time.time()
            class_result = self.audio_classifier.classify(chunk)
            if class_result:  # 缓冲满时才返回结果
                self.last_audio_class = class_result
                self.cnn_inference_count += 1
                self.timing['audio_cnn'] = (time.time() - cnn_start) * 1000

                # 生成 CNN 分类事件
                self.event_generator.process_audio_class(
                    audio_type=class_result.audio_type.value,
                    confidence=class_result.confidence
                )

    def _update_gui_data(self, frame, motion_result):
        """更新GUI数据"""
        from gui.monitor import VisualizationData, PerformanceMetrics
        import numpy as np

        # 计算FPS
        elapsed = time.time() - self.start_time if self.start_time else 0
        fps = self.frame_count / elapsed if elapsed > 0 else 0.0

        # 准备音频数据
        audio_waveform = None
        audio_spectrum = None
        audio_rms = 0.0

        if self.last_audio_result:
            audio_rms = self.last_audio_result.features.rms

            # 构建频谱显示（使用频段能量）
            # 将3个频段能量扩展为可视化的频谱条
            low_energy = self.last_audio_result.features.low_energy
            mid_energy = self.last_audio_result.features.mid_energy
            high_energy = self.last_audio_result.features.high_energy

            # 创建20个频谱条用于显示
            audio_spectrum = np.zeros(20)
            audio_spectrum[0:6] = low_energy  # 低频段
            audio_spectrum[6:14] = mid_energy  # 中频段
            audio_spectrum[14:20] = high_energy  # 高频段

        # 从音频分析器获取最近的波形（如果有）
        if self.enable_audio and self.audio_analyzer and hasattr(self.audio_analyzer, 'last_chunk_data'):
            audio_waveform = self.audio_analyzer.last_chunk_data

        # 准备运动掩码（如果检测到运动）
        motion_mask = None
        if motion_result.has_motion and hasattr(motion_result, 'diff_frame'):
            motion_mask = motion_result.diff_frame

        # 收集最近事件
        recent_events = []
        if hasattr(self.event_generator, 'recent_events'):
            recent_events = self.event_generator.recent_events

        # 性能指标
        metrics = PerformanceMetrics(
            fps=fps,
            frame_latency_ms=self.timing.get('frame_latency', 0.0),
            motion_detect_ms=self.timing.get('motion_detect', 0.0),
            motion_cnn_ms=self.timing.get('motion_cnn', 0.0),
            audio_analyze_ms=self.timing.get('audio_analyze', 0.0),
            audio_cnn_ms=self.timing.get('audio_cnn', 0.0),
            total_process_ms=self.timing.get('total_process', 0.0),
            sram_usage_bytes=50 * 1024  # 估算值
        )

        # 构建可视化数据包
        viz_data = VisualizationData(
            frame=frame.data if hasattr(frame, 'data') else frame,
            motion_mask=motion_mask,
            motion_strength=motion_result.motion_ratio,
            audio_waveform=audio_waveform,
            audio_spectrum=audio_spectrum,
            audio_rms=audio_rms,
            current_state=self.state_machine.state,
            state_output=self.state_machine.get_current_output(),
            recent_events=recent_events,
            metrics=metrics
        )

        # 更新GUI
        self.gui.update_data(viz_data)

    def _print_status_line(self, motion_result):
        """打印状态行（单行刷新）"""
        state = self.state_machine.state.name
        output = self.state_machine.get_current_output()

        motion_bar = self._make_bar(motion_result.motion_ratio, width=6)

        # CNN 运动分类
        if self.last_motion_class:
            motion_type = MOTION_TYPE_NAMES[self.last_motion_class.motion_type][:2]
        else:
            motion_type = "--"

        # 音频信息
        if self.last_audio_result:
            audio_rms = self.last_audio_result.features.rms
            audio_bar = self._make_bar(min(1.0, audio_rms / 5000), width=4)
            if self.last_audio_result.is_voice_like:
                audio_icon = "🗣"
            elif self.last_audio_result.is_silence:
                audio_icon = "🔇"
            else:
                audio_icon = "🔊"
        else:
            audio_bar = "[░░░░]"
            audio_icon = "🔇"

        # CNN 音频分类
        if self.last_audio_class:
            audio_type = AUDIO_TYPE_NAMES[self.last_audio_class.audio_type][:2]
        else:
            audio_type = "--"

        status = (
            f"\r[帧{self.frame_count:04d}] "
            f"{state:9s} "
            f"{output.expression:10s} "
            f"视觉:{motion_bar}{motion_type} "
            f"音频:{audio_icon}{audio_bar}{audio_type} "
        )

        # 使用 \r 覆盖同一行
        sys.stdout.write(status)
        sys.stdout.flush()

    def _make_bar(self, ratio: float, width: int = 10) -> str:
        """生成进度条"""
        filled = int(ratio * width)
        return "[" + "█" * filled + "░" * (width - filled) + "]"

    def _print_summary(self):
        """打印运行统计"""
        elapsed = time.time() - self.start_time if self.start_time else 0
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        audio_rate = self.audio_chunk_count / elapsed if elapsed > 0 else 0
        cnn_rate = self.cnn_inference_count / elapsed if elapsed > 0 else 0

        print(f"运行时间: {elapsed:.1f} 秒")
        print(f"视觉帧数: {self.frame_count} ({fps:.2f} FPS)")
        print(f"音频块数: {self.audio_chunk_count} ({audio_rate:.1f} 块/秒)")
        print(f"CNN 推理: {self.cnn_inference_count} ({cnn_rate:.1f} 次/秒)")
        print(f"事件数量: {self.event_count}")
        print(f"最终状态: {self.state_machine.state.name}")
        print("=" * 70)


# ==================== 内存使用报告 ====================


def print_memory_analysis(enable_cnn: bool = True):
    """打印 ESP32-S3 内存使用分析"""
    print("\n" + "=" * 70)
    print("ESP32-S3 内存使用分析")
    print("=" * 70)

    print("\n[SRAM 使用（工作内存）]")
    sram_items = [
        ("视觉帧缓冲 ×2", 160 * 120 * 2, "当前帧 + 上一帧"),
        ("运动检测工作区", 1024, "临时变量"),
        ("音频块缓冲", 1600 * 2, "100ms @ 16kHz int16"),
        ("FFT 工作区", 256 * 4 + 128 * 4, "complex + 频谱"),
        ("mel 滤波器组", 16 * 129 * 4, "预计算 mel 滤波器"),
        ("mel 帧缓冲", 16 * 10 * 4, "10 帧 mel 特征"),
        ("事件系统", 512, "防抖器 ×4 + 事件结构"),
        ("状态机", 256, "状态 + 计时器"),
        ("系统开销", 4096, "栈、堆管理等"),
    ]

    if enable_cnn:
        sram_items.extend([
            ("CNN 视觉工作区", 32 * 24 + 2048, "下采样帧 + 中间层"),
            ("CNN 音频工作区", 16 * 10 + 1024, "mel 输入 + 中间层"),
        ])

    sram_total = 0
    for name, size, note in sram_items:
        sram_total += size
        print(f"  {name:20s}: {size:6d} B  ({note})")

    print("-" * 70)
    print(f"  {'SRAM 总计':20s}: {sram_total:6d} B  ({sram_total/1024:.1f} KB)")
    print(f"  {'ESP32-S3 SRAM':20s}: {512*1024:6d} B  (512 KB)")
    print(f"  {'使用率':20s}: {sram_total/(512*1024)*100:6.2f}%")

    if enable_cnn:
        print("\n[Flash 使用（模型权重）]")
        flash_items = [
            ("MotionNet 参数", 6000 * 4, "~6K 参数 × 4 字节"),
            ("AudioNet 参数", 8000 * 4, "~8K 参数 × 4 字节"),
        ]

        flash_total = 0
        for name, size, note in flash_items:
            flash_total += size
            print(f"  {name:20s}: {size:6d} B  ({note})")

        print("-" * 70)
        print(f"  {'Flash 总计':20s}: {flash_total:6d} B  ({flash_total/1024:.1f} KB)")
        print(f"  {'量化后 (int8)':20s}: {flash_total//4:6d} B  ({flash_total/1024/4:.1f} KB)")
        print(f"  {'模型限制':20s}: {60*1024:6d} B  (60 KB)")

    print()
    print("  注：音频原始缓冲(96KB)放 PSRAM，不占 SRAM")
    print("=" * 70 + "\n")


# ==================== 入口 ====================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seedling - ESP32-S3 AI 宠物原型")
    parser.add_argument("--no-audio", action="store_true", help="禁用音频")
    parser.add_argument("--no-cnn", action="store_true", help="禁用 CNN 分类")
    parser.add_argument("--gui", action="store_true", help="启用GUI监控界面（低延迟调试模式）")
    args = parser.parse_args()

    enable_audio = not args.no_audio
    enable_cnn = not args.no_cnn
    enable_gui = args.gui

    if not enable_gui:
        print_memory_analysis(enable_cnn=enable_cnn)
    pet = SeedlingPet(enable_audio=enable_audio, enable_cnn=enable_cnn, enable_gui=enable_gui)
    pet.run()
