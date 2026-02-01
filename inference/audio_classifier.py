"""
音频分类器 - 基于 Tiny CNN 的声音类型识别

ESP32-S3 设计理念：
- 输入：16 mel 频带 × 10 帧 = 160 特征（约 1 秒音频）
- 输出：4 类 (SILENCE / NOISE / VOICE / OTHER)
- 用途：区分人声和环境噪音

为什么用 mel 频谱：
- mel 频谱比原始波形更紧凑
- 16 个频带足够区分人声特征
- 计算量在 ESP32 可承受范围内

网络架构（AudioNet）：
  Input: 1×16×10 (mel 频谱)
  → Conv2D 3×3 (1→16 通道)
  → DS-Conv 3×3 (16→32 通道)
  → Global Avg Pool
  → Dense (32→4)
  → Softmax

参数量: ~8000（约 32KB float32 / 8KB int8）
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import Tuple, Optional, List
from enum import Enum, auto
from collections import deque

from models.tiny_cnn import (
    TinyCNN, DSConvBlock,
    Conv2DParams, DepthwiseConv2DParams, PointwiseConv2DParams, DenseParams,
    conv2d, relu6, global_avg_pool, dense, softmax,
    create_random_weights, create_zeros
)
from perception.audio import AudioChunk, SAMPLE_RATE


# ==================== 常量 ====================
NUM_MEL_BANDS = 16      # Mel 频带数量
NUM_FRAMES = 10         # 时间帧数（每帧 100ms，共 1 秒）
MIN_INFERENCE_TIME = 0.025  # 最小推理时间 25ms


class AudioType(Enum):
    """音频类型"""
    SILENCE = 0     # 静音
    NOISE = 1       # 环境噪音
    VOICE = 2       # 人声
    OTHER = 3       # 其他声音（音乐、动物叫声等）


AUDIO_TYPE_NAMES = {
    AudioType.SILENCE: "静音",
    AudioType.NOISE: "噪音",
    AudioType.VOICE: "人声",
    AudioType.OTHER: "其他",
}


@dataclass
class AudioClassResult:
    """音频分类结果"""
    audio_type: AudioType         # 音频类型
    confidence: float             # 置信度 (0.0 - 1.0)
    probabilities: np.ndarray     # 各类概率
    inference_time_ms: float      # 推理耗时


# ==================== Mel 特征提取 ====================


class MelExtractor:
    """
    简化版 Mel 特征提取器

    ESP32 实现注意：
    - 使用预计算的 mel 滤波器组
    - 避免使用 log（可用近似）
    - 使用定点运算
    """

    def __init__(self, n_mels: int = NUM_MEL_BANDS, n_fft: int = 256):
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = n_fft // 2

        # 预计算 mel 滤波器组
        self.mel_filters = self._create_mel_filterbank()

        # 窗函数
        self.window = np.hanning(n_fft).astype(np.float32)

    def _create_mel_filterbank(self) -> np.ndarray:
        """创建 mel 滤波器组"""
        # 简化版：线性分布的三角滤波器
        n_freqs = self.n_fft // 2 + 1

        # mel 频率边界（简化版）
        mel_low = 0
        mel_high = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
        mel_points = np.linspace(mel_low, mel_high, self.n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)

        # 转换为 FFT bin 索引
        bin_points = np.floor((self.n_fft + 1) * hz_points / SAMPLE_RATE).astype(int)
        bin_points = np.clip(bin_points, 0, n_freqs - 1)

        # 创建三角滤波器
        filters = np.zeros((self.n_mels, n_freqs), dtype=np.float32)
        for i in range(self.n_mels):
            left = bin_points[i]
            center = bin_points[i + 1]
            right = bin_points[i + 2]

            # 上升沿
            for j in range(left, center):
                if center > left:
                    filters[i, j] = (j - left) / (center - left)
            # 下降沿
            for j in range(center, right):
                if right > center:
                    filters[i, j] = (right - j) / (right - center)

        return filters

    def extract(self, audio: np.ndarray) -> np.ndarray:
        """
        提取 mel 频谱

        参数:
            audio: 音频数据 (int16)

        返回:
            mel 频谱 (n_mels,) - 单帧
        """
        # 转换为浮点并归一化
        audio_float = audio.astype(np.float32) / 32768.0

        # 取前 n_fft 个样本
        if len(audio_float) >= self.n_fft:
            frame = audio_float[:self.n_fft]
        else:
            frame = np.pad(audio_float, (0, self.n_fft - len(audio_float)))

        # 加窗
        frame = frame * self.window

        # FFT
        spectrum = np.abs(np.fft.rfft(frame)) ** 2

        # 应用 mel 滤波器
        mel_spectrum = np.dot(self.mel_filters, spectrum)

        # 对数压缩（加小值避免 log(0)）
        mel_spectrum = np.log(mel_spectrum + 1e-10)

        return mel_spectrum


# ==================== AudioNet 模型 ====================


class AudioNet(TinyCNN):
    """
    音频分类网络

    输入：1×16×10（mel 频谱图）
    - 16 个 mel 频带
    - 10 个时间帧（约 1 秒）
    """

    def __init__(self):
        super().__init__()
        self.num_classes = 4

        # 第一层：标准卷积 1→16
        self.conv1_params = Conv2DParams(
            weights=create_random_weights((16, 1, 3, 3)),
            bias=create_zeros((16,)),
            stride=1,
            padding=1
        )

        # DS-Conv 块: 16→32
        self.layers.append(DSConvBlock(
            dw_params=DepthwiseConv2DParams(
                weights=create_random_weights((16, 1, 3, 3)),
                bias=create_zeros((16,)),
                stride=2,
                padding=1
            ),
            pw_params=PointwiseConv2DParams(
                weights=create_random_weights((32, 16, 1, 1)),
                bias=create_zeros((32,))
            )
        ))

        # 全连接分类器
        self.fc_params = DenseParams(
            weights=create_random_weights((4, 32)),
            bias=create_zeros((4,))
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        if x.ndim == 2:
            x = x.reshape(1, 1, x.shape[0], x.shape[1])
        elif x.ndim == 3:
            x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2])

        # 卷积层
        x = conv2d(x, self.conv1_params)
        x = relu6(x)

        for layer in self.layers:
            x = layer.forward(x)

        # 全局池化 + 分类
        x = global_avg_pool(x)
        x = dense(x, self.fc_params)

        return x

    @property
    def param_count(self) -> int:
        count = self.conv1_params.weights.size + self.conv1_params.bias.size
        for layer in self.layers:
            count += layer.param_count
        count += self.fc_params.weights.size + self.fc_params.bias.size
        return count


# ==================== 音频分类器 ====================


class AudioClassifier:
    """
    音频分类器

    工作流程：
    1. 缓存多个音频块（累积约 1 秒）
    2. 提取 mel 特征
    3. 构建 mel 频谱图
    4. CNN 推理
    5. 返回分类结果

    内存占用：
    - 音频缓冲: 10 × 1600 × 2 = 32KB（放 PSRAM）
    - Mel 特征: 16 × 10 × 4 = 640 字节
    - 模型参数: ~32KB
    - 总计: ~35KB SRAM + 32KB PSRAM
    """

    def __init__(self):
        self.model = AudioNet()
        self.mel_extractor = MelExtractor()

        # 帧缓冲（最多保存 NUM_FRAMES 帧的 mel 特征）
        self.mel_buffer: deque = deque(maxlen=NUM_FRAMES)

        print(f"[AudioClassifier] 初始化")
        print(f"[AudioClassifier] 输入尺寸: {NUM_MEL_BANDS}×{NUM_FRAMES}")
        print(f"[AudioClassifier] 参数量: {self.model.param_count}")
        print(f"[AudioClassifier] 模型大小: {self.model.model_size_bytes/1024:.1f}KB (float32)")

    def classify(self, chunk: AudioChunk) -> Optional[AudioClassResult]:
        """
        对音频块进行分类

        参数:
            chunk: 音频块

        返回:
            AudioClassResult: 分类结果（缓冲满时），否则 None
        """
        start_time = time.time()

        # 提取 mel 特征
        mel_frame = self.mel_extractor.extract(chunk.data)
        self.mel_buffer.append(mel_frame)

        # 缓冲未满时返回 None
        if len(self.mel_buffer) < NUM_FRAMES:
            return None

        # 构建 mel 频谱图 (n_mels × n_frames)
        mel_spectrogram = np.stack(list(self.mel_buffer), axis=1)

        # CNN 推理
        audio_type, confidence, probs = self._infer(mel_spectrogram)

        # 模拟延迟
        self._simulate_delay(start_time)

        return AudioClassResult(
            audio_type=audio_type,
            confidence=confidence,
            probabilities=probs,
            inference_time_ms=(time.time() - start_time) * 1000
        )

    def _infer(self, mel_spectrogram: np.ndarray) -> Tuple[AudioType, float, np.ndarray]:
        """
        CNN 推理

        注意：当前使用启发式规则模拟训练后的行为
        """
        # 计算特征统计
        mean_energy = np.mean(mel_spectrogram)
        std_energy = np.std(mel_spectrogram)

        # 低频能量 vs 高频能量
        low_band_energy = np.mean(mel_spectrogram[:NUM_MEL_BANDS//2, :])
        high_band_energy = np.mean(mel_spectrogram[NUM_MEL_BANDS//2:, :])

        # 启发式规则（模拟训练后的分类行为）
        if mean_energy < -8:  # 非常安静
            probs = np.array([0.85, 0.10, 0.03, 0.02])
        elif std_energy < 1.0:  # 稳定的背景噪音
            probs = np.array([0.1, 0.75, 0.10, 0.05])
        elif low_band_energy > high_band_energy and std_energy > 2.0:
            # 低频能量高 + 变化大 → 可能是人声
            probs = np.array([0.05, 0.15, 0.70, 0.10])
        else:
            # 其他声音
            probs = np.array([0.1, 0.3, 0.2, 0.4])

        # 添加随机性
        noise = np.random.randn(4) * 0.05
        probs = softmax(np.log(probs + 1e-10) + noise)

        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        audio_type = AudioType(pred_class)

        return audio_type, confidence, probs

    def _simulate_delay(self, start_time: float):
        """模拟推理延迟"""
        elapsed = time.time() - start_time
        if elapsed < MIN_INFERENCE_TIME:
            time.sleep(MIN_INFERENCE_TIME - elapsed)

    def reset(self):
        """重置分类器"""
        self.mel_buffer.clear()


# ==================== 测试 ====================


if __name__ == "__main__":
    from perception.audio import AudioDowngrader

    print("=" * 50)
    print("音频分类器测试")
    print("=" * 50)

    classifier = AudioClassifier()

    with AudioDowngrader(use_simulation=True) as audio:
        try:
            result_count = 0
            chunk_count = 0

            while result_count < 10:  # 获取 10 个分类结果
                chunk = audio.read_chunk(timeout=0.2)
                if chunk is None:
                    continue

                chunk_count += 1
                result = classifier.classify(chunk)

                if result:
                    result_count += 1
                    type_name = AUDIO_TYPE_NAMES[result.audio_type]
                    probs_str = " ".join([f"{p:.2f}" for p in result.probabilities])

                    print(f"[结果 {result_count:02d}] "
                          f"{type_name:4s} "
                          f"置信度:{result.confidence:.2f} "
                          f"概率:[{probs_str}] "
                          f"耗时:{result.inference_time_ms:.0f}ms")
                else:
                    print(f"  缓冲中... ({len(classifier.mel_buffer)}/{NUM_FRAMES})")

        except KeyboardInterrupt:
            print("\n测试结束")
