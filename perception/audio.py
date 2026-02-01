"""
音频感知降级层 - 模拟 ESP32-S3 + I2S 麦克风能力

ESP32-S3 约束说明：
- I2S 数字麦克风（如 INMP441）典型配置：16kHz 采样率
- 单次录音缓冲区 ≤ 3 秒（避免占用过多 PSRAM）
- 16kHz × 3秒 × 2字节(int16) = 96KB（放 PSRAM，不占 SRAM）
- 实际处理采用分块方式，每块约 50-100ms

内存预算：
- 音频缓冲区放 PSRAM（8MB 可用）
- 只在 SRAM 中保留当前处理块（~3.2KB）
"""

import numpy as np
import time
import threading
import queue
from dataclasses import dataclass
from typing import Optional

# 尝试导入 pyaudio，如果失败则使用模拟模式
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("[Audio] 警告: pyaudio 未安装，将使用模拟模式")

# ==================== 硬件约束常量 ====================
SAMPLE_RATE = 16000          # ESP32 I2S 典型采样率
CHUNK_DURATION_MS = 100      # 每块时长（毫秒）
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)  # 1600 样本/块
MAX_RECORD_SEC = 3           # 最大录音时长
CHANNELS = 1                 # 单声道

# 计算内存
BYTES_PER_SAMPLE = 2         # int16
CHUNK_BYTES = CHUNK_SAMPLES * BYTES_PER_SAMPLE  # 3200 字节/块


@dataclass
class AudioChunk:
    """音频数据块"""
    data: np.ndarray          # int16 数组，长度 = CHUNK_SAMPLES
    timestamp: float          # 时间戳
    chunk_id: int             # 块序号

    @property
    def duration_ms(self) -> float:
        """块时长（毫秒）"""
        return len(self.data) / SAMPLE_RATE * 1000

    @property
    def memory_bytes(self) -> int:
        """内存占用（字节）"""
        return self.data.nbytes


class AudioDowngrader:
    """
    音频降级器 - 模拟 ESP32-S3 I2S 麦克风输入

    职责：
    1. 打开麦克风（或模拟）
    2. 强制 16kHz 单声道
    3. 分块输出（每块 100ms = 1600 样本）
    4. 提供非阻塞读取接口

    线程模型：
    - 后台线程持续采集音频
    - 主线程通过队列获取音频块
    - 队列最大长度限制，避免内存溢出
    """

    def __init__(self, use_simulation: bool = False):
        """
        参数:
            use_simulation: 强制使用模拟模式（用于测试）
        """
        self.use_simulation = use_simulation or not PYAUDIO_AVAILABLE

        self.audio: Optional['pyaudio.PyAudio'] = None
        self.stream = None
        self.chunk_id = 0

        # 音频块队列（最多缓存 1 秒 = 10 块）
        self.chunk_queue: queue.Queue = queue.Queue(maxsize=10)

        # 后台采集线程
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # 模拟模式参数
        self._sim_last_time = 0.0

    def open(self) -> bool:
        """打开音频输入"""
        if self.use_simulation:
            print(f"[Audio] 模拟模式启动")
            print(f"[Audio] 采样率: {SAMPLE_RATE} Hz, 块大小: {CHUNK_SAMPLES} 样本")
            self._running = True
            self._thread = threading.Thread(target=self._simulate_loop, daemon=True)
            self._thread.start()
            return True

        try:
            self.audio = pyaudio.PyAudio()
            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SAMPLES
            )
            print(f"[Audio] 麦克风已打开")
            print(f"[Audio] 采样率: {SAMPLE_RATE} Hz, 块大小: {CHUNK_SAMPLES} 样本")
            print(f"[Audio] 单块内存: {CHUNK_BYTES} 字节 (~3.2KB)")

            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return True

        except Exception as e:
            print(f"[Audio] 错误：无法打开麦克风: {e}")
            print(f"[Audio] 切换到模拟模式")
            self.use_simulation = True
            return self.open()

    def close(self):
        """关闭音频输入"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.audio:
            self.audio.terminate()

        print("[Audio] 音频输入已关闭")

    def read_chunk(self, timeout: float = 0.1) -> Optional[AudioChunk]:
        """
        读取一个音频块（非阻塞）

        参数:
            timeout: 等待超时（秒）

        返回:
            AudioChunk 或 None（如果超时）
        """
        try:
            return self.chunk_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _capture_loop(self):
        """后台采集线程（真实麦克风）"""
        while self._running:
            try:
                # 读取音频数据
                raw_data = self.stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
                audio_data = np.frombuffer(raw_data, dtype=np.int16)

                self.chunk_id += 1
                chunk = AudioChunk(
                    data=audio_data,
                    timestamp=time.time(),
                    chunk_id=self.chunk_id
                )

                # 尝试放入队列，如果满了就丢弃最旧的
                try:
                    self.chunk_queue.put_nowait(chunk)
                except queue.Full:
                    try:
                        self.chunk_queue.get_nowait()  # 丢弃最旧的
                        self.chunk_queue.put_nowait(chunk)
                    except:
                        pass

            except Exception as e:
                if self._running:
                    print(f"[Audio] 采集错误: {e}")
                    time.sleep(0.1)

    def _simulate_loop(self):
        """后台模拟线程（生成测试音频）"""
        chunk_interval = CHUNK_DURATION_MS / 1000.0

        while self._running:
            current_time = time.time()

            # 控制模拟频率
            if current_time - self._sim_last_time < chunk_interval:
                time.sleep(0.01)
                continue

            self._sim_last_time = current_time

            # 生成模拟音频（随机噪声 + 偶尔的脉冲）
            # 模拟环境噪声：低幅度随机值
            noise = np.random.randint(-500, 500, CHUNK_SAMPLES, dtype=np.int16)

            # 10% 概率生成一个较大的声音事件
            if np.random.random() < 0.1:
                # 模拟声音事件：正弦波 + 噪声
                t = np.linspace(0, CHUNK_DURATION_MS / 1000, CHUNK_SAMPLES)
                freq = np.random.choice([300, 500, 800, 1000])  # 随机频率
                amplitude = np.random.randint(3000, 10000)
                signal = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.int16)
                audio_data = signal + noise
            else:
                audio_data = noise

            self.chunk_id += 1
            chunk = AudioChunk(
                data=audio_data,
                timestamp=current_time,
                chunk_id=self.chunk_id
            )

            try:
                self.chunk_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self.chunk_queue.get_nowait()
                    self.chunk_queue.put_nowait(chunk)
                except:
                    pass

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("音频降级模块测试")
    print("按 Ctrl+C 退出")
    print("=" * 50)

    # 使用模拟模式进行测试
    with AudioDowngrader(use_simulation=True) as audio:
        try:
            chunk_count = 0
            start_time = time.time()

            while chunk_count < 50:  # 测试 50 个块（约 5 秒）
                chunk = audio.read_chunk(timeout=0.2)
                if chunk is None:
                    continue

                chunk_count += 1

                # 计算 RMS（简单的能量指标）
                rms = np.sqrt(np.mean(chunk.data.astype(np.float32) ** 2))

                # 打印信息
                print(f"[块 {chunk.chunk_id:04d}] "
                      f"样本数: {len(chunk.data)} | "
                      f"内存: {chunk.memory_bytes} B | "
                      f"RMS: {rms:8.1f}")

            elapsed = time.time() - start_time
            print(f"\n测试完成: {chunk_count} 块, 用时 {elapsed:.1f}秒")

        except KeyboardInterrupt:
            print("\n测试中断")
