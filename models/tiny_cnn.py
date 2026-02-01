"""
Tiny CNN 框架 - 纯 NumPy 实现，模拟 TensorFlow Lite Micro

ESP32-S3 设计理念：
- 使用深度可分离卷积（Depthwise Separable Conv）减少参数
- 所有权重预加载到内存，无需动态分配
- 推理时只需简单的矩阵运算
- 支持 int8 量化（这里用 float32 模拟，设计时考虑量化友好）

内存优化：
- 使用双缓冲：交替使用两个缓冲区
- 避免大型中间张量
- 权重可以放 Flash（ESP32 有 4-16MB Flash）

为什么不用 PyTorch/TensorFlow：
- 模拟 ESP32 无法运行这些框架
- 纯 NumPy 更接近 C 实现
- 便于理解和调试
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import json
import os

# ==================== 层定义 ====================


@dataclass
class Conv2DParams:
    """2D 卷积层参数"""
    weights: np.ndarray   # shape: (out_ch, in_ch, kH, kW)
    bias: np.ndarray      # shape: (out_ch,)
    stride: int = 1
    padding: int = 0


@dataclass
class DepthwiseConv2DParams:
    """深度卷积参数（每个输入通道单独卷积）"""
    weights: np.ndarray   # shape: (in_ch, 1, kH, kW)
    bias: np.ndarray      # shape: (in_ch,)
    stride: int = 1
    padding: int = 0


@dataclass
class PointwiseConv2DParams:
    """逐点卷积参数（1×1 卷积）"""
    weights: np.ndarray   # shape: (out_ch, in_ch, 1, 1)
    bias: np.ndarray      # shape: (out_ch,)


@dataclass
class DenseParams:
    """全连接层参数"""
    weights: np.ndarray   # shape: (out_features, in_features)
    bias: np.ndarray      # shape: (out_features,)


# ==================== 运算函数 ====================


def conv2d(x: np.ndarray, params: Conv2DParams) -> np.ndarray:
    """
    2D 卷积（简化实现，用于小型网络）

    参数:
        x: 输入张量 (batch, channels, height, width)
        params: 卷积参数

    返回:
        输出张量 (batch, out_channels, out_height, out_width)
    """
    batch, in_ch, H, W = x.shape
    out_ch, _, kH, kW = params.weights.shape
    stride = params.stride
    pad = params.padding

    # 填充
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')

    out_H = (H + 2 * pad - kH) // stride + 1
    out_W = (W + 2 * pad - kW) // stride + 1

    # 卷积（简单循环实现，ESP32 上会用优化的实现）
    output = np.zeros((batch, out_ch, out_H, out_W), dtype=np.float32)

    for b in range(batch):
        for oc in range(out_ch):
            for oh in range(out_H):
                for ow in range(out_W):
                    h_start = oh * stride
                    w_start = ow * stride
                    patch = x[b, :, h_start:h_start+kH, w_start:w_start+kW]
                    output[b, oc, oh, ow] = np.sum(patch * params.weights[oc]) + params.bias[oc]

    return output


def depthwise_conv2d(x: np.ndarray, params: DepthwiseConv2DParams) -> np.ndarray:
    """
    深度卷积（每个通道独立卷积）

    比标准卷积更高效：
    - 标准卷积: O(in_ch × out_ch × kH × kW × H × W)
    - 深度卷积: O(in_ch × kH × kW × H × W)
    """
    batch, in_ch, H, W = x.shape
    _, _, kH, kW = params.weights.shape
    stride = params.stride
    pad = params.padding

    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')

    out_H = (H + 2 * pad - kH) // stride + 1
    out_W = (W + 2 * pad - kW) // stride + 1

    output = np.zeros((batch, in_ch, out_H, out_W), dtype=np.float32)

    for b in range(batch):
        for c in range(in_ch):
            for oh in range(out_H):
                for ow in range(out_W):
                    h_start = oh * stride
                    w_start = ow * stride
                    patch = x[b, c, h_start:h_start+kH, w_start:w_start+kW]
                    output[b, c, oh, ow] = np.sum(patch * params.weights[c, 0]) + params.bias[c]

    return output


def pointwise_conv2d(x: np.ndarray, params: PointwiseConv2DParams) -> np.ndarray:
    """
    逐点卷积（1×1 卷积，用于通道混合）
    """
    batch, in_ch, H, W = x.shape
    out_ch = params.weights.shape[0]

    # 1×1 卷积等价于全连接（对每个像素位置）
    x_flat = x.reshape(batch, in_ch, -1)  # (batch, in_ch, H*W)
    w_flat = params.weights.reshape(out_ch, in_ch)  # (out_ch, in_ch)

    output = np.einsum('oi,bih->boh', w_flat, x_flat)  # (batch, out_ch, H*W)
    output = output + params.bias.reshape(1, -1, 1)
    output = output.reshape(batch, out_ch, H, W)

    return output


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU 激活函数"""
    return np.maximum(0, x)


def relu6(x: np.ndarray) -> np.ndarray:
    """ReLU6 激活函数（量化友好）"""
    return np.clip(x, 0, 6)


def global_avg_pool(x: np.ndarray) -> np.ndarray:
    """全局平均池化"""
    return np.mean(x, axis=(2, 3))  # (batch, channels)


def dense(x: np.ndarray, params: DenseParams) -> np.ndarray:
    """全连接层"""
    return np.dot(x, params.weights.T) + params.bias


def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax 函数"""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# ==================== DS-CNN 块 ====================


class DSConvBlock:
    """
    深度可分离卷积块 (Depthwise Separable Convolution)

    结构: DepthwiseConv → ReLU6 → PointwiseConv → ReLU6

    参数量对比（3×3 卷积，in_ch=16, out_ch=32）:
    - 标准卷积: 16 × 32 × 3 × 3 = 4608
    - DS卷积: 16 × 3 × 3 + 16 × 32 = 144 + 512 = 656
    - 节省: 85%
    """

    def __init__(self, dw_params: DepthwiseConv2DParams, pw_params: PointwiseConv2DParams):
        self.dw_params = dw_params
        self.pw_params = pw_params

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = depthwise_conv2d(x, self.dw_params)
        x = relu6(x)
        x = pointwise_conv2d(x, self.pw_params)
        x = relu6(x)
        return x

    @property
    def param_count(self) -> int:
        dw = self.dw_params.weights.size + self.dw_params.bias.size
        pw = self.pw_params.weights.size + self.pw_params.bias.size
        return dw + pw


# ==================== Tiny CNN 模型 ====================


class TinyCNN:
    """
    Tiny CNN 基类

    设计约束：
    - 总参数 < 15000（约 60KB float32 / 15KB int8）
    - 层数 ≤ 4
    - 推理延迟目标 < 50ms @ ESP32-S3 240MHz
    """

    def __init__(self):
        self.layers: List = []
        self.fc_params: Optional[DenseParams] = None
        self.num_classes = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        # 确保输入是 4D: (batch, channels, height, width)
        if x.ndim == 2:
            x = x.reshape(1, 1, x.shape[0], x.shape[1])
        elif x.ndim == 3:
            x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2])

        # 卷积层
        for layer in self.layers:
            x = layer.forward(x)

        # 全局平均池化
        x = global_avg_pool(x)

        # 全连接分类器
        x = dense(x, self.fc_params)

        return x

    def predict(self, x: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        预测类别

        返回:
            (预测类别索引, softmax 概率)
        """
        logits = self.forward(x)
        probs = softmax(logits)
        pred_class = np.argmax(probs, axis=-1)
        return int(pred_class[0]), probs[0]

    @property
    def param_count(self) -> int:
        """总参数数量"""
        count = 0
        for layer in self.layers:
            count += layer.param_count
        if self.fc_params:
            count += self.fc_params.weights.size + self.fc_params.bias.size
        return count

    @property
    def model_size_bytes(self) -> int:
        """模型大小（float32）"""
        return self.param_count * 4

    @property
    def model_size_int8_bytes(self) -> int:
        """模型大小（int8 量化后）"""
        return self.param_count


# ==================== 工具函数 ====================


def create_random_weights(shape: Tuple, scale: float = 0.1) -> np.ndarray:
    """创建随机权重（用于初始化）"""
    return np.random.randn(*shape).astype(np.float32) * scale


def create_zeros(shape: Tuple) -> np.ndarray:
    """创建零偏置"""
    return np.zeros(shape, dtype=np.float32)


# ==================== 测试 ====================


if __name__ == "__main__":
    print("=" * 50)
    print("Tiny CNN 框架测试")
    print("=" * 50)

    # 创建一个简单的 DS-CNN 块
    dw_params = DepthwiseConv2DParams(
        weights=create_random_weights((8, 1, 3, 3)),
        bias=create_zeros((8,)),
        stride=1,
        padding=1
    )
    pw_params = PointwiseConv2DParams(
        weights=create_random_weights((16, 8, 1, 1)),
        bias=create_zeros((16,))
    )

    block = DSConvBlock(dw_params, pw_params)
    print(f"DS-Conv 块参数量: {block.param_count}")

    # 测试前向传播
    x = np.random.randn(1, 8, 24, 32).astype(np.float32)
    y = block.forward(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")

    # 参数量分析
    print()
    print("参数量对比 (8→16 通道, 3×3 卷积):")
    standard_conv = 8 * 16 * 3 * 3 + 16
    ds_conv = 8 * 3 * 3 + 8 + 8 * 16 + 16
    print(f"  标准卷积: {standard_conv}")
    print(f"  DS 卷积:  {ds_conv}")
    print(f"  节省: {(1 - ds_conv/standard_conv)*100:.1f}%")
