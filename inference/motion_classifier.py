"""
运动分类器 - 基于 Tiny CNN 的运动类型识别

ESP32-S3 设计理念：
- 输入：32×24 灰度帧差图（从 160×120 下采样 5 倍）
- 输出：3 类 (NO_MOTION / SMALL_MOTION / LARGE_MOTION)
- 用途：区分"轻微晃动"和"明显接近"

为什么需要 CNN：
- 帧差法只能检测"有没有动"
- CNN 可以识别运动的"模式"（如：整体移动 vs 局部抖动）
- 可以区分"有人走过来"和"窗帘飘动"

网络架构（MotionNet）：
  Input: 1×32×24 (灰度帧差图)
  → Conv2D 3×3 (1→8 通道)
  → DS-Conv 3×3 (8→16 通道)
  → DS-Conv 3×3 (16→32 通道)
  → Global Avg Pool
  → Dense (32→3)
  → Softmax

参数量: ~6000（约 24KB float32 / 6KB int8）
"""

import numpy as np
import time
import cv2
from dataclasses import dataclass
from typing import Tuple, Optional
from enum import Enum, auto

from models.tiny_cnn import (
    TinyCNN, DSConvBlock,
    Conv2DParams, DepthwiseConv2DParams, PointwiseConv2DParams, DenseParams,
    conv2d, relu6, global_avg_pool, dense, softmax,
    create_random_weights, create_zeros
)
from perception.vision import DowngradedFrame, FRAME_WIDTH, FRAME_HEIGHT


# ==================== 常量 ====================
CNN_INPUT_WIDTH = 32    # CNN 输入宽度（160/5）
CNN_INPUT_HEIGHT = 24   # CNN 输入高度（120/5）
MIN_INFERENCE_TIME = 0.025  # 最小推理时间 25ms（CNN 比帧差法慢）


class MotionType(Enum):
    """运动类型"""
    NO_MOTION = 0       # 无运动
    SMALL_MOTION = 1    # 小幅运动（如：手势、物体晃动）
    LARGE_MOTION = 2    # 大幅运动（如：人走动、接近）


MOTION_TYPE_NAMES = {
    MotionType.NO_MOTION: "静止",
    MotionType.SMALL_MOTION: "小动作",
    MotionType.LARGE_MOTION: "大动作",
}


@dataclass
class MotionClassResult:
    """运动分类结果"""
    motion_type: MotionType       # 运动类型
    confidence: float             # 置信度 (0.0 - 1.0)
    probabilities: np.ndarray     # 各类概率
    inference_time_ms: float      # 推理耗时
    frame_id: int                 # 帧 ID


# ==================== MotionNet 模型 ====================


class MotionNet(TinyCNN):
    """
    运动分类网络

    架构设计考虑：
    - 第一层用标准卷积提取基础特征
    - 后续用 DS-Conv 减少参数
    - 3×3 卷积核足够捕捉运动边缘
    """

    def __init__(self):
        super().__init__()
        self.num_classes = 3

        # 第一层：标准卷积 1→8
        self.conv1_params = Conv2DParams(
            weights=create_random_weights((8, 1, 3, 3)),
            bias=create_zeros((8,)),
            stride=2,
            padding=1
        )

        # DS-Conv 块 1: 8→16
        self.layers.append(DSConvBlock(
            dw_params=DepthwiseConv2DParams(
                weights=create_random_weights((8, 1, 3, 3)),
                bias=create_zeros((8,)),
                stride=2,
                padding=1
            ),
            pw_params=PointwiseConv2DParams(
                weights=create_random_weights((16, 8, 1, 1)),
                bias=create_zeros((16,))
            )
        ))

        # DS-Conv 块 2: 16→32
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
            weights=create_random_weights((3, 32)),
            bias=create_zeros((3,))
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        # 确保输入是 4D
        if x.ndim == 2:
            x = x.reshape(1, 1, x.shape[0], x.shape[1])
        elif x.ndim == 3:
            x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2])

        # 第一层卷积
        x = conv2d(x, self.conv1_params)
        x = relu6(x)

        # DS-Conv 层
        for layer in self.layers:
            x = layer.forward(x)

        # 全局平均池化 + 分类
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


# ==================== 运动分类器 ====================


class MotionClassifier:
    """
    运动分类器

    工作流程：
    1. 缓存上一帧
    2. 计算帧差
    3. 下采样到 32×24
    4. CNN 推理
    5. 返回分类结果

    内存占用：
    - 上一帧缓存: 160×120 = 19.2KB
    - CNN 输入: 32×24 = 768 字节
    - 模型参数: ~24KB
    - 工作缓冲: ~5KB
    - 总计: ~50KB
    """

    def __init__(self, use_pretrained: bool = False):
        """
        参数:
            use_pretrained: 是否加载预训练权重（未来实现）
        """
        self.model = MotionNet()
        self.prev_frame: Optional[np.ndarray] = None

        print(f"[MotionClassifier] 初始化")
        print(f"[MotionClassifier] 输入尺寸: {CNN_INPUT_WIDTH}×{CNN_INPUT_HEIGHT}")
        print(f"[MotionClassifier] 参数量: {self.model.param_count}")
        print(f"[MotionClassifier] 模型大小: {self.model.model_size_bytes/1024:.1f}KB (float32)")
        print(f"[MotionClassifier] 量化后: {self.model.model_size_int8_bytes/1024:.1f}KB (int8)")

    def classify(self, frame: DowngradedFrame) -> MotionClassResult:
        """
        对运动进行分类

        参数:
            frame: 降级后的帧

        返回:
            MotionClassResult: 分类结果
        """
        start_time = time.time()

        # 第一帧无法分类
        if self.prev_frame is None:
            self.prev_frame = frame.data.copy()
            self._simulate_delay(start_time)
            return MotionClassResult(
                motion_type=MotionType.NO_MOTION,
                confidence=1.0,
                probabilities=np.array([1.0, 0.0, 0.0]),
                inference_time_ms=(time.time() - start_time) * 1000,
                frame_id=frame.frame_id
            )

        # 计算帧差
        diff = np.abs(
            frame.data.astype(np.float32) - self.prev_frame.astype(np.float32)
        )

        # 下采样到 CNN 输入尺寸
        diff_small = cv2.resize(
            diff,
            (CNN_INPUT_WIDTH, CNN_INPUT_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        # 归一化到 [0, 1]
        diff_normalized = diff_small / 255.0

        # CNN 推理
        motion_type, confidence, probs = self._infer(diff_normalized)

        # 更新上一帧
        self.prev_frame = frame.data.copy()

        # 模拟延迟
        self._simulate_delay(start_time)

        return MotionClassResult(
            motion_type=motion_type,
            confidence=confidence,
            probabilities=probs,
            inference_time_ms=(time.time() - start_time) * 1000,
            frame_id=frame.frame_id
        )

    def _infer(self, diff: np.ndarray) -> Tuple[MotionType, float, np.ndarray]:
        """
        CNN 推理

        注意：当前使用随机权重，实际效果取决于训练
        这里加入一些启发式规则来模拟合理的分类行为
        """
        # 计算帧差统计（辅助判断）
        mean_diff = np.mean(diff)
        max_diff = np.max(diff)

        # 启发式规则（模拟训练后的行为）
        # 实际使用时应该加载训练好的权重
        if mean_diff < 0.02:
            # 几乎没有变化
            probs = np.array([0.9, 0.08, 0.02])
        elif mean_diff < 0.08:
            # 小幅变化
            probs = np.array([0.1, 0.75, 0.15])
        else:
            # 大幅变化
            probs = np.array([0.05, 0.2, 0.75])

        # 添加一些随机性（模拟 CNN 的不确定性）
        noise = np.random.randn(3) * 0.05
        probs = softmax(np.log(probs + 1e-10) + noise)

        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        motion_type = MotionType(pred_class)

        return motion_type, confidence, probs

    def _simulate_delay(self, start_time: float):
        """模拟 ESP32 推理延迟"""
        elapsed = time.time() - start_time
        if elapsed < MIN_INFERENCE_TIME:
            time.sleep(MIN_INFERENCE_TIME - elapsed)

    def reset(self):
        """重置分类器状态"""
        self.prev_frame = None


# ==================== 测试 ====================


if __name__ == "__main__":
    from perception.vision import VisionDowngrader

    print("=" * 50)
    print("运动分类器测试")
    print("按 Ctrl+C 退出")
    print("=" * 50)

    classifier = MotionClassifier()

    with VisionDowngrader() as vision:
        try:
            for i in range(30):
                frame = vision.read_frame()
                if frame is None:
                    continue

                result = classifier.classify(frame)

                type_name = MOTION_TYPE_NAMES[result.motion_type]
                probs_str = " ".join([f"{p:.2f}" for p in result.probabilities])

                print(f"[帧 {result.frame_id:03d}] "
                      f"{type_name:6s} "
                      f"置信度:{result.confidence:.2f} "
                      f"概率:[{probs_str}] "
                      f"耗时:{result.inference_time_ms:.0f}ms")

        except KeyboardInterrupt:
            print("\n测试结束")
