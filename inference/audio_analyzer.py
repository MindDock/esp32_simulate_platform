"""
音频特征分析器 - 模拟 ESP32-S3 音频处理能力

ESP32-S3 约束说明：
- 无法运行复杂的 DSP 算法
- 只能做简单的时域/频域特征提取
- FFT 可用但需要限制点数（通常 256 或 512 点）
- 推理延迟模拟 ≥20ms

支持的特征：
1. RMS 能量 - 整体响度
2. 频段能量 - 低频/中频/高频分布
3. 过零率 - 简单的语音/噪声区分
4. 人声似然度 - 基于频段比例的简单判断

为什么这样设计：
- RMS：ESP32 可以用整数运算高效计算
- 频段能量：256 点 FFT 在 ESP32 上约 1-2ms
- 过零率：纯整数计数，几乎零开销
- 无 MFCC：MFCC 需要 mel 滤波器组，ESP32 内存和算力不足
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import Optional
from perception.audio import AudioChunk, SAMPLE_RATE

# ==================== 算法参数 ====================
FFT_SIZE = 256              # FFT 点数（ESP32 可承受）
MIN_INFERENCE_TIME = 0.020  # 最小推理时间 20ms

# 频段划分（基于 FFT bin）
# 16kHz 采样率，256 点 FFT，每个 bin = 16000/256 = 62.5Hz
LOW_FREQ_BINS = (1, 8)      # 62.5Hz - 500Hz（低频，如低沉声音）
MID_FREQ_BINS = (8, 32)     # 500Hz - 2000Hz（中频，人声主要区域）
HIGH_FREQ_BINS = (32, 64)   # 2000Hz - 4000Hz（高频，如高音/噪声）

# 阈值
RMS_SILENCE_THRESHOLD = 200     # 低于此值视为静音
RMS_LOUD_THRESHOLD = 2000       # 高于此值视为大声
VOICE_MID_RATIO_THRESHOLD = 0.4 # 中频占比超过此值可能是人声


@dataclass
class AudioFeatures:
    """音频特征"""
    rms: float                 # RMS 能量 (0 - 32768)
    low_energy: float          # 低频能量
    mid_energy: float          # 中频能量
    high_energy: float         # 高频能量
    zero_crossing_rate: float  # 过零率 (0.0 - 1.0)
    inference_time_ms: float   # 推理耗时
    chunk_id: int              # 对应的音频块 ID


@dataclass
class AudioResult:
    """音频分析结果"""
    features: AudioFeatures    # 原始特征
    is_silence: bool           # 是否静音
    is_loud: bool              # 是否大声
    is_voice_like: bool        # 是否像人声
    confidence: float          # 判断置信度 (0.0 - 1.0)


class AudioAnalyzer:
    """
    音频分析器

    算法流程（模拟 ESP32 实现）：
    1. 计算 RMS 能量（时域）
    2. 计算过零率（时域）
    3. 256 点 FFT（频域）
    4. 计算频段能量（频域）
    5. 综合判断声音类型

    内存占用分析：
    - 输入缓冲: 3.2KB（外部传入）
    - FFT 工作区: 256 × 4 = 1KB（complex64）
    - 频谱: 128 × 4 = 0.5KB（float32）
    - 总计约 5KB，在 SRAM 预算内
    """

    def __init__(self):
        # 汉宁窗（预计算，避免每次重新生成）
        self.window = np.hanning(FFT_SIZE).astype(np.float32)

        # 保存最近的音频块数据（用于GUI波形显示）
        self.last_chunk_data = None

        print(f"[AudioAnalyzer] 初始化")
        print(f"[AudioAnalyzer] FFT 大小: {FFT_SIZE}")
        print(f"[AudioAnalyzer] 频率分辨率: {SAMPLE_RATE/FFT_SIZE:.1f} Hz/bin")
        print(f"[AudioAnalyzer] 最小推理延迟: {MIN_INFERENCE_TIME*1000:.0f}ms")

    def analyze(self, chunk: AudioChunk) -> AudioResult:
        """
        分析音频块

        参数:
            chunk: 音频数据块

        返回:
            AudioResult: 分析结果
        """
        start_time = time.time()
        data = chunk.data.astype(np.float32)

        # 保存最近的音频数据用于GUI波形显示
        self.last_chunk_data = data.copy()

        # === 1. RMS 能量 ===
        rms = np.sqrt(np.mean(data ** 2))

        # === 2. 过零率 ===
        # 计算符号变化次数
        signs = np.sign(data)
        zero_crossings = np.sum(np.abs(np.diff(signs)) > 0)
        zcr = zero_crossings / len(data)

        # === 3. 频谱分析 ===
        # 取前 FFT_SIZE 个样本进行分析
        if len(data) >= FFT_SIZE:
            segment = data[:FFT_SIZE] * self.window
        else:
            # 填充零
            segment = np.zeros(FFT_SIZE, dtype=np.float32)
            segment[:len(data)] = data[:len(data)] * self.window[:len(data)]

        # FFT（ESP32 可用 CMSIS-DSP 的 arm_cfft_f32）
        spectrum = np.abs(np.fft.rfft(segment))

        # === 4. 频段能量 ===
        low_energy = np.sum(spectrum[LOW_FREQ_BINS[0]:LOW_FREQ_BINS[1]] ** 2)
        mid_energy = np.sum(spectrum[MID_FREQ_BINS[0]:MID_FREQ_BINS[1]] ** 2)
        high_energy = np.sum(spectrum[HIGH_FREQ_BINS[0]:HIGH_FREQ_BINS[1]] ** 2)

        total_energy = low_energy + mid_energy + high_energy + 1e-10  # 避免除零

        # === 5. 判断声音类型 ===
        is_silence = rms < RMS_SILENCE_THRESHOLD
        is_loud = rms > RMS_LOUD_THRESHOLD

        # 人声判断：中频占比高 + 过零率适中
        mid_ratio = mid_energy / total_energy
        is_voice_like = (
            not is_silence and
            mid_ratio > VOICE_MID_RATIO_THRESHOLD and
            0.05 < zcr < 0.3  # 人声过零率通常在这个范围
        )

        # 置信度：基于中频占比
        confidence = min(1.0, mid_ratio / VOICE_MID_RATIO_THRESHOLD) if is_voice_like else 0.0

        # 模拟最小推理延迟
        self._simulate_delay(start_time)
        inference_time = (time.time() - start_time) * 1000

        features = AudioFeatures(
            rms=rms,
            low_energy=low_energy,
            mid_energy=mid_energy,
            high_energy=high_energy,
            zero_crossing_rate=zcr,
            inference_time_ms=inference_time,
            chunk_id=chunk.chunk_id
        )

        return AudioResult(
            features=features,
            is_silence=is_silence,
            is_loud=is_loud,
            is_voice_like=is_voice_like,
            confidence=confidence
        )

    def _simulate_delay(self, start_time: float):
        """模拟 ESP32 最小推理延迟"""
        elapsed = time.time() - start_time
        if elapsed < MIN_INFERENCE_TIME:
            time.sleep(MIN_INFERENCE_TIME - elapsed)

    @property
    def memory_usage_bytes(self) -> int:
        """估算内存使用量"""
        return (
            self.window.nbytes +       # 窗函数
            FFT_SIZE * 4 +             # FFT 工作区（估算）
            (FFT_SIZE // 2 + 1) * 4    # 频谱
        )


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from perception.audio import AudioDowngrader

    print("=" * 50)
    print("音频分析模块测试")
    print("=" * 50)

    analyzer = AudioAnalyzer()
    print(f"分析器内存占用: {analyzer.memory_usage_bytes} 字节")

    with AudioDowngrader(use_simulation=True) as audio:
        try:
            for i in range(30):  # 测试 30 个块（约 3 秒）
                chunk = audio.read_chunk(timeout=0.2)
                if chunk is None:
                    continue

                result = analyzer.analyze(chunk)

                # 状态图标
                if result.is_silence:
                    status = "🔇 静音"
                elif result.is_voice_like:
                    status = "🗣️ 人声"
                elif result.is_loud:
                    status = "🔊 大声"
                else:
                    status = "🔈 声音"

                # 频段条形图
                total = result.features.low_energy + result.features.mid_energy + result.features.high_energy + 1
                low_bar = "█" * int(result.features.low_energy / total * 10)
                mid_bar = "█" * int(result.features.mid_energy / total * 10)
                high_bar = "█" * int(result.features.high_energy / total * 10)

                print(f"[块 {result.features.chunk_id:03d}] {status:8s} | "
                      f"RMS:{result.features.rms:6.0f} | "
                      f"低:{low_bar:10s} 中:{mid_bar:10s} 高:{high_bar:10s} | "
                      f"{result.features.inference_time_ms:.0f}ms")

        except KeyboardInterrupt:
            print("\n测试结束")
