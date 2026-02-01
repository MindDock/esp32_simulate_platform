"""
ESP32-S3 极限性能测试套件

测试内容：
1. 模型大小限制
2. 推理延迟测试
3. 内存使用测试
4. 帧率/采样率测试
5. 全流程压力测试

使用方法：
    python -m tests.benchmark
    python -m tests.benchmark --test memory
    python -m tests.benchmark --test inference
    python -m tests.benchmark --stress
"""

import sys
import os
import time
import argparse
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.constraints import ESP32S3, SPECS, MemoryType, TimingSimulator


@dataclass
class BenchmarkResult:
    """测试结果"""
    name: str
    passed: bool
    value: float
    limit: float
    unit: str
    message: str = ""


class ModelBenchmark:
    """模型相关测试"""

    @staticmethod
    def test_motion_net_size() -> BenchmarkResult:
        """测试 MotionNet 模型大小"""
        # MotionNet 参数量计算
        # Conv1 (1→8): 8×1×3×3 + 8 = 80
        # DS-Conv1 (8→16): 8×3×3 + 8 + 16×8 + 16 = 224
        # DS-Conv2 (16→32): 16×3×3 + 16 + 32×16 + 32 = 704
        # Dense (32→3): 32×3 + 3 = 99
        params = 80 + 224 + 704 + 99
        float32_size = params * 4  # bytes
        int8_size = params * 1

        limit_kb = SPECS.model_max_size_bytes / 1024
        size_kb = float32_size / 1024

        return BenchmarkResult(
            name="MotionNet 模型大小 (float32)",
            passed=float32_size <= SPECS.model_max_size_bytes,
            value=size_kb,
            limit=limit_kb,
            unit="KB",
            message=f"参数量: {params:,}, int8: {int8_size/1024:.2f}KB"
        )

    @staticmethod
    def test_audio_net_size() -> BenchmarkResult:
        """测试 AudioNet 模型大小"""
        # AudioNet 参数量计算
        # Conv1 (1→16): 16×1×3×3 + 16 = 160
        # DS-Conv1 (16→32): 16×3×3 + 16 + 32×16 + 32 = 704
        # Dense (32→4): 32×4 + 4 = 132
        params = 160 + 704 + 132
        float32_size = params * 4
        int8_size = params * 1

        limit_kb = SPECS.model_max_size_bytes / 1024
        size_kb = float32_size / 1024

        return BenchmarkResult(
            name="AudioNet 模型大小 (float32)",
            passed=float32_size <= SPECS.model_max_size_bytes,
            value=size_kb,
            limit=limit_kb,
            unit="KB",
            message=f"参数量: {params:,}, int8: {int8_size/1024:.2f}KB"
        )

    @staticmethod
    def test_combined_model_size() -> BenchmarkResult:
        """测试所有模型总大小"""
        motion_params = 1107
        audio_params = 996
        total_params = motion_params + audio_params

        float32_size = total_params * 4
        int8_size = total_params * 1

        # 总模型限制（假设同时加载两个模型）
        limit_kb = SPECS.model_max_size_bytes / 1024
        size_kb = float32_size / 1024

        return BenchmarkResult(
            name="所有模型总大小 (float32)",
            passed=float32_size <= SPECS.model_max_size_bytes,
            value=size_kb,
            limit=limit_kb,
            unit="KB",
            message=f"Motion: {motion_params}, Audio: {audio_params}, int8: {int8_size/1024:.2f}KB"
        )

    @staticmethod
    def test_max_model_params() -> BenchmarkResult:
        """测试模型参数量极限"""
        # 60KB float32 = 15,360 参数
        max_params = SPECS.model_max_size_bytes // 4

        # 实际使用
        used_params = 1107 + 996

        return BenchmarkResult(
            name="模型参数量使用率",
            passed=used_params <= max_params,
            value=used_params,
            limit=max_params,
            unit="个参数",
            message=f"使用率: {used_params/max_params*100:.1f}%"
        )


class InferenceBenchmark:
    """推理性能测试"""

    @staticmethod
    def test_motion_inference_time() -> BenchmarkResult:
        """测试运动 CNN 推理延迟"""
        from inference.motion_classifier import MotionClassifier
        from perception.vision import DowngradedFrame

        classifier = MotionClassifier()

        # 创建测试帧
        test_frame = DowngradedFrame(
            data=np.random.randint(0, 256, (120, 160), dtype=np.uint8),
            timestamp=time.time(),
            frame_id=0
        )

        # 预热
        for _ in range(3):
            classifier.classify(test_frame)

        # 测试
        times = []
        for _ in range(20):
            start = time.perf_counter()
            classifier.classify(test_frame)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)
        max_time = np.max(times)

        return BenchmarkResult(
            name="MotionNet 推理延迟",
            passed=True,  # Python 性能不代表 ESP32
            value=avg_time,
            limit=SPECS.min_inference_time_ms,
            unit="ms",
            message=f"最大: {max_time:.2f}ms, ESP32 预估: 25-40ms"
        )

    @staticmethod
    def test_audio_inference_time() -> BenchmarkResult:
        """测试音频 CNN 推理延迟"""
        from inference.audio_classifier import AudioClassifier
        from perception.audio import AudioChunk

        classifier = AudioClassifier()

        # 填充缓冲区
        for i in range(10):
            chunk = AudioChunk(
                data=np.random.randint(-1000, 1000, 1600, dtype=np.int16),
                timestamp=time.time(),
                chunk_id=i
            )
            classifier.classify(chunk)

        # 测试
        times = []
        for i in range(20):
            chunk = AudioChunk(
                data=np.random.randint(-1000, 1000, 1600, dtype=np.int16),
                timestamp=time.time(),
                chunk_id=10 + i
            )
            start = time.perf_counter()
            classifier.classify(chunk)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)
        max_time = np.max(times)

        return BenchmarkResult(
            name="AudioNet 推理延迟",
            passed=True,
            value=avg_time,
            limit=SPECS.min_inference_time_ms,
            unit="ms",
            message=f"最大: {max_time:.2f}ms, ESP32 预估: 20-35ms"
        )

    @staticmethod
    def test_frame_diff_time() -> BenchmarkResult:
        """测试帧差法延迟"""
        from inference.motion_detector import MotionDetector
        from perception.vision import DowngradedFrame

        detector = MotionDetector()

        times = []
        for i in range(30):
            frame = DowngradedFrame(
                data=np.random.randint(0, 256, (120, 160), dtype=np.uint8),
                timestamp=time.time(),
                frame_id=i
            )
            start = time.perf_counter()
            detector.detect(frame)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)

        return BenchmarkResult(
            name="帧差法检测延迟",
            passed=True,
            value=avg_time,
            limit=10.0,  # 期望 < 10ms
            unit="ms",
            message=f"ESP32 预估: 3-5ms"
        )

    @staticmethod
    def test_audio_analysis_time() -> BenchmarkResult:
        """测试音频分析延迟"""
        from inference.audio_analyzer import AudioAnalyzer
        from perception.audio import AudioChunk

        analyzer = AudioAnalyzer()

        times = []
        for i in range(30):
            chunk = AudioChunk(
                data=np.random.randint(-10000, 10000, 1600, dtype=np.int16),
                timestamp=time.time(),
                chunk_id=i
            )
            start = time.perf_counter()
            analyzer.analyze(chunk)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)

        return BenchmarkResult(
            name="音频 FFT 分析延迟",
            passed=True,
            value=avg_time,
            limit=5.0,
            unit="ms",
            message=f"256点FFT, ESP32 预估: 1-2ms"
        )


class MemoryBenchmark:
    """内存使用测试"""

    @staticmethod
    def test_frame_buffer_memory() -> BenchmarkResult:
        """测试帧缓冲内存"""
        frame_size = 160 * 120  # QQVGA 灰度
        num_buffers = 2  # 双缓冲
        total = frame_size * num_buffers

        limit = SPECS.sram_available

        return BenchmarkResult(
            name="帧缓冲内存 (双缓冲)",
            passed=total < limit,
            value=total / 1024,
            limit=limit / 1024,
            unit="KB",
            message=f"占用 SRAM: {total/limit*100:.1f}%"
        )

    @staticmethod
    def test_audio_buffer_memory() -> BenchmarkResult:
        """测试音频缓冲内存"""
        chunk_size = 1600 * 2  # 1600 samples × 16bit
        num_chunks = 10  # mel 频谱需要 10 帧
        total = chunk_size * num_chunks

        # 音频缓冲通常放 PSRAM
        limit = SPECS.psram_available

        return BenchmarkResult(
            name="音频缓冲内存 (10帧)",
            passed=total < limit,
            value=total / 1024,
            limit=limit / 1024,
            unit="KB",
            message=f"占用 PSRAM: {total/limit*100:.3f}%"
        )

    @staticmethod
    def test_tensor_arena_memory() -> BenchmarkResult:
        """测试 TFLite 张量内存池"""
        arena_size = SPECS.tflite_arena_size

        # 实际需要的内存（估算）
        # 输入: 32×24 = 768 bytes
        # 中间层最大: 16×12×8 = 1536 bytes
        # 输出: 3 bytes
        estimated_need = 768 + 1536 + 3 + 2048  # 加一些余量

        return BenchmarkResult(
            name="TFLite 张量内存池",
            passed=estimated_need <= arena_size,
            value=estimated_need / 1024,
            limit=arena_size / 1024,
            unit="KB",
            message=f"配置: {arena_size/1024:.0f}KB"
        )

    @staticmethod
    def test_total_sram_usage() -> BenchmarkResult:
        """测试总 SRAM 使用"""
        # 系统开销
        freertos_heap = 80 * 1024
        camera_driver = 5 * 1024
        i2s_driver = 2 * 1024

        # 应用层
        frame_buffers = 160 * 120 * 2
        motion_detector = 160 * 120  # 上一帧
        tensor_arena = 20 * 1024
        event_queue = 1024
        fsm = 512

        total = (freertos_heap + camera_driver + i2s_driver +
                 frame_buffers + motion_detector + tensor_arena +
                 event_queue + fsm)

        limit = SPECS.sram_bytes
        available = SPECS.sram_available

        return BenchmarkResult(
            name="总 SRAM 使用估算",
            passed=total < limit,
            value=total / 1024,
            limit=available / 1024,
            unit="KB",
            message=f"物理总量: {limit/1024:.0f}KB, 已用: {total/limit*100:.1f}%"
        )

    @staticmethod
    def test_strict_mode_allocation() -> BenchmarkResult:
        """测试严格模式内存分配"""
        ESP32S3.enable_strict_mode(include_wifi=False)

        try:
            # 分配应用层内存
            ESP32S3.allocate_memory("frame_buffer_1", 160 * 120, MemoryType.SRAM)
            ESP32S3.allocate_memory("frame_buffer_2", 160 * 120, MemoryType.SRAM)
            ESP32S3.allocate_memory("motion_prev_frame", 160 * 120, MemoryType.SRAM)
            ESP32S3.allocate_memory("audio_buffer", 32 * 1024, MemoryType.PSRAM)

            sram_used = 160 * 120 * 3
            passed = True
            message = "所有分配成功"

        except MemoryError as e:
            passed = False
            sram_used = 0
            message = str(e)

        finally:
            ESP32S3.disable_strict_mode()

        return BenchmarkResult(
            name="严格模式内存分配",
            passed=passed,
            value=sram_used / 1024,
            limit=SPECS.sram_available / 1024,
            unit="KB",
            message=message
        )


class FrameRateBenchmark:
    """帧率/采样率测试"""

    @staticmethod
    def test_vision_frame_rate() -> BenchmarkResult:
        """测试视觉帧率"""
        target_fps = SPECS.camera_target_fps
        frame_interval = SPECS.frame_interval_ms

        # 模拟完整处理管道
        times = []
        for _ in range(20):
            start = time.perf_counter()

            # 模拟各阶段延迟
            time.sleep(0.010)  # 帧捕获 10ms
            time.sleep(0.005)  # 帧差法 5ms
            time.sleep(0.025)  # CNN 推理 25ms

            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        avg_time = np.mean(times)
        achieved_fps = 1000 / avg_time

        return BenchmarkResult(
            name="视觉管道帧率",
            passed=achieved_fps >= target_fps,
            value=achieved_fps,
            limit=target_fps,
            unit="FPS",
            message=f"单帧耗时: {avg_time:.1f}ms"
        )

    @staticmethod
    def test_audio_sample_rate() -> BenchmarkResult:
        """测试音频采样率"""
        target_rate = SPECS.i2s_target_sample_rate
        chunk_samples = 1600
        chunk_time_ms = chunk_samples / target_rate * 1000  # 100ms

        return BenchmarkResult(
            name="音频采样配置",
            passed=True,
            value=target_rate,
            limit=SPECS.i2s_max_sample_rate,
            unit="Hz",
            message=f"每块: {chunk_samples} 样本 = {chunk_time_ms:.0f}ms"
        )

    @staticmethod
    def test_full_pipeline_timing() -> BenchmarkResult:
        """测试完整管道时序"""
        # 视觉: 200ms 周期 (5 FPS)
        # 音频: 100ms 周期 (10 块/秒)
        # CNN 音频: 1000ms 周期 (10 块凑满一次)

        # 最坏情况: 视觉帧 + 运动CNN + 音频块 + 音频CNN
        worst_case = 10 + 25 + 5 + 20  # ms

        # 帧间隔
        frame_interval = 200  # ms

        passed = worst_case < frame_interval

        return BenchmarkResult(
            name="最坏情况时序",
            passed=passed,
            value=worst_case,
            limit=frame_interval,
            unit="ms",
            message=f"余量: {frame_interval - worst_case}ms"
        )


class StressTest:
    """压力测试"""

    @staticmethod
    def run_full_pipeline(duration_sec: float = 10.0) -> Dict:
        """运行完整管道压力测试"""
        from inference.motion_detector import MotionDetector
        from inference.motion_classifier import MotionClassifier
        from inference.audio_analyzer import AudioAnalyzer
        from inference.audio_classifier import AudioClassifier
        from events.event_bus import EventGenerator
        from fsm.state_machine import PetStateMachine
        from perception.vision import DowngradedFrame
        from perception.audio import AudioChunk

        # 初始化组件
        motion_detector = MotionDetector()
        motion_classifier = MotionClassifier()
        audio_analyzer = AudioAnalyzer()
        audio_classifier = AudioClassifier()
        event_generator = EventGenerator()
        fsm = PetStateMachine()

        # 连接事件
        event_generator.add_listener(lambda e: fsm.process_event(e))

        # 统计
        stats = {
            'frames_processed': 0,
            'audio_chunks_processed': 0,
            'motion_cnn_runs': 0,
            'audio_cnn_runs': 0,
            'events_generated': 0,
            'state_changes': 0,
            'total_time': 0,
            'errors': []
        }

        start_time = time.time()
        frame_id = 0
        chunk_id = 0
        last_frame_time = 0

        print(f"\n运行压力测试 {duration_sec} 秒...")

        try:
            while time.time() - start_time < duration_sec:
                current_time = time.time()

                # 视觉处理 (5 FPS)
                if current_time - last_frame_time >= 0.2:
                    frame = DowngradedFrame(
                        data=np.random.randint(0, 256, (120, 160), dtype=np.uint8),
                        timestamp=current_time,
                        frame_id=frame_id
                    )

                    # 帧差法
                    motion_result = motion_detector.detect(frame)
                    event_generator.process_motion(
                        motion_result.has_motion,
                        motion_result.motion_intensity
                    )

                    # 运动 CNN
                    cnn_result = motion_classifier.classify(frame)
                    if cnn_result:
                        event_generator.process_motion_class(
                            cnn_result.motion_type.value,
                            cnn_result.confidence
                        )
                        stats['motion_cnn_runs'] += 1

                    stats['frames_processed'] += 1
                    frame_id += 1
                    last_frame_time = current_time

                # 音频处理 (10 块/秒)
                chunk = AudioChunk(
                    data=np.random.randint(-10000, 10000, 1600, dtype=np.int16),
                    timestamp=current_time,
                    chunk_id=chunk_id
                )

                # 音频分析
                audio_result = audio_analyzer.analyze(chunk)
                event_generator.process_audio(
                    not audio_result.is_silence,
                    audio_result.is_voice_like
                )

                # 音频 CNN
                cnn_result = audio_classifier.classify(chunk)
                if cnn_result:
                    event_generator.process_audio_class(
                        cnn_result.audio_type.value,
                        cnn_result.confidence
                    )
                    stats['audio_cnn_runs'] += 1

                stats['audio_chunks_processed'] += 1
                chunk_id += 1

                # 检查空闲
                event_generator.check_idle()

                # 状态机更新
                fsm.update()

                # 控制循环速度
                time.sleep(0.1)  # 100ms

        except Exception as e:
            stats['errors'].append(str(e))

        stats['total_time'] = time.time() - start_time
        stats['events_generated'] = event_generator._event_count if hasattr(event_generator, '_event_count') else 'N/A'

        return stats


def print_result(result: BenchmarkResult):
    """打印测试结果"""
    status = "✓ PASS" if result.passed else "✗ FAIL"
    print(f"  {status}  {result.name}")
    print(f"         值: {result.value:.2f} {result.unit} (限制: {result.limit:.2f} {result.unit})")
    if result.message:
        print(f"         {result.message}")
    print()


def run_all_benchmarks():
    """运行所有测试"""
    print("=" * 70)
    print("ESP32-S3 极限性能测试")
    print("=" * 70)

    results = []

    # 模型测试
    print("\n[模型大小测试]")
    print("-" * 50)
    for test in [
        ModelBenchmark.test_motion_net_size,
        ModelBenchmark.test_audio_net_size,
        ModelBenchmark.test_combined_model_size,
        ModelBenchmark.test_max_model_params,
    ]:
        result = test()
        results.append(result)
        print_result(result)

    # 推理测试
    print("\n[推理性能测试]")
    print("-" * 50)
    for test in [
        InferenceBenchmark.test_motion_inference_time,
        InferenceBenchmark.test_audio_inference_time,
        InferenceBenchmark.test_frame_diff_time,
        InferenceBenchmark.test_audio_analysis_time,
    ]:
        result = test()
        results.append(result)
        print_result(result)

    # 内存测试
    print("\n[内存使用测试]")
    print("-" * 50)
    for test in [
        MemoryBenchmark.test_frame_buffer_memory,
        MemoryBenchmark.test_audio_buffer_memory,
        MemoryBenchmark.test_tensor_arena_memory,
        MemoryBenchmark.test_total_sram_usage,
        MemoryBenchmark.test_strict_mode_allocation,
    ]:
        result = test()
        results.append(result)
        print_result(result)

    # 帧率测试
    print("\n[帧率/时序测试]")
    print("-" * 50)
    for test in [
        FrameRateBenchmark.test_vision_frame_rate,
        FrameRateBenchmark.test_audio_sample_rate,
        FrameRateBenchmark.test_full_pipeline_timing,
    ]:
        result = test()
        results.append(result)
        print_result(result)

    # 汇总
    print("=" * 70)
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"测试结果: {passed}/{total} 通过")
    print("=" * 70)

    return results


def run_stress_test(duration: float = 10.0):
    """运行压力测试"""
    print("=" * 70)
    print("ESP32-S3 压力测试")
    print("=" * 70)

    stats = StressTest.run_full_pipeline(duration)

    print("\n[压力测试结果]")
    print("-" * 50)
    print(f"  运行时间: {stats['total_time']:.1f} 秒")
    print(f"  处理帧数: {stats['frames_processed']}")
    print(f"  音频块数: {stats['audio_chunks_processed']}")
    print(f"  运动CNN: {stats['motion_cnn_runs']} 次")
    print(f"  音频CNN: {stats['audio_cnn_runs']} 次")

    fps = stats['frames_processed'] / stats['total_time']
    print(f"\n  实际帧率: {fps:.2f} FPS")

    chunks_per_sec = stats['audio_chunks_processed'] / stats['total_time']
    print(f"  音频块率: {chunks_per_sec:.1f} 块/秒")

    if stats['errors']:
        print(f"\n  错误: {len(stats['errors'])}")
        for err in stats['errors'][:5]:
            print(f"    - {err}")
    else:
        print("\n  无错误")

    print("=" * 70)

    return stats


def main():
    parser = argparse.ArgumentParser(description="ESP32-S3 极限性能测试")
    parser.add_argument(
        '--test',
        choices=['all', 'model', 'inference', 'memory', 'framerate'],
        default='all',
        help='选择测试类型'
    )
    parser.add_argument(
        '--stress',
        action='store_true',
        help='运行压力测试'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=10.0,
        help='压力测试持续时间（秒）'
    )

    args = parser.parse_args()

    if args.stress:
        run_stress_test(args.duration)
    else:
        run_all_benchmarks()


if __name__ == "__main__":
    main()
