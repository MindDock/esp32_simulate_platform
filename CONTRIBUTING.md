# 贡献指南

感谢你对 Seedling 项目的关注！我们欢迎任何形式的贡献。

## 如何贡献

### 报告 Bug

1. 在 [Issues](https://github.com/quyangminddock/esp32_simulate_platform/issues) 中搜索是否已有相同问题
2. 如果没有，创建新 Issue，并提供：
   - 清晰的问题描述
   - 复现步骤
   - 期望行为 vs 实际行为
   - 环境信息（Python 版本、操作系统等）

### 提交新功能

1. 先创建 Issue 讨论你的想法
2. Fork 本仓库
3. 创建特性分支：`git checkout -b feature/your-feature`
4. 编写代码和测试
5. 确保所有测试通过：`python -m tests.benchmark`
6. 提交 Pull Request

### 代码规范

- 遵循 PEP 8 Python 代码风格
- 使用有意义的变量和函数名
- 添加必要的注释（中英文均可）
- 保持函数简洁，单一职责

### 提交信息规范

```
<type>: <description>

[optional body]
```

类型包括：
- `feat`: 新功能
- `fix`: Bug 修复
- `docs`: 文档更新
- `refactor`: 重构
- `test`: 测试相关
- `chore`: 构建/工具相关

示例：
```
feat: 添加触摸传感器支持
fix: 修复音频防抖逻辑
docs: 更新部署指南
```

## 开发环境

```bash
# 克隆你的 Fork
git clone https://github.com/YOUR_USERNAME/seedling.git
cd seedling

# 安装依赖
pip install numpy opencv-python

# 运行测试
python -m tests.benchmark

# 运行主程序
python main.py
```

## 硬件约束提醒

本项目的核心目标是 **严格模拟 ESP32-S3 的真实能力边界**。

提交代码时请确保：
- 模型总大小不超过 60KB
- SRAM 使用不超过 100KB
- 遵循现有的分辨率和采样率约束

## 联系我们

如有问题，请通过 Issue 与我们联系。

再次感谢你的贡献！ 🌱
