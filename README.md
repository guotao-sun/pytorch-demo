# pytorch-demo

PyTorch 最小可跑通的手写数字识别示例：用 10 张 MNIST 数字图片训练一个全连接网络，再加载参数做推理。目的是跑通完整训练流程，不是训练一个实用模型。

## 训练流程

数据加载 → 模型 → 损失函数 → 优化器 → 训练循环（前向传播 → 算损失 → 反向传播 → 更新参数）→ 保存 → 加载 → 推理

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `src/my_project/download_mnist_digits.py` | 下载 MNIST，每个数字导出 1 张 PNG（最近邻放大 10 倍，方便肉眼看点阵） |
| `src/my_project/main.py` | 训练 + 保存模型参数 + 加载推理 |
| `src/my_project/infer.py` | 纯推理：加载 `qynet.pth` 直接预测，不含训练代码 |
| `src/my_project/digit_images/` | 10 张示例图片，已随仓库提供 |

每个脚本配一份同名 `*_config.json`（路径、训练参数等按功能分组）。配置缺失时脚本会自动生成默认模板并退出，确认后再次运行即可。

## 快速开始

环境要求：Python >= 3.12，用 [uv](https://docs.astral.sh/uv/) 管理依赖。

```powershell
# 1. 克隆并安装依赖
git clone https://github.com/guotao-sun/pytorch-demo.git
cd pytorch-demo
uv sync

# 2. 训练 + 推理（生成 qynet.pth）
uv run python src/my_project/main.py

# 3. 纯推理
uv run python src/my_project/infer.py
```

注意：仓库里的 `*_config.json` 记录的是本机的绝对路径。克隆到其他机器或目录后，删掉这三份配置再运行，脚本会按当前目录自动生成适配的新模板。

示例图片已在仓库里，无需重新下载。如需重新生成：

```powershell
uv run python src/my_project/download_mnist_digits.py
```

## 模型结构

全连接网络 QYnet：784 → 256 → 128 → 64 → 10。

- 隐藏层用 ReLU 激活
- 输出层不加 softmax，CrossEntropyLoss 直接接收原始 logits
- 优化器 Adam（学习率 0.001），batch size 5，训练 100 轮

## 说明

- 训练和测试用的是同一批 10 张图，准确率 100% 只代表模型记住了它们，不代表能泛化到新的手写数字。
- `.venv/`、`mnist_data/`、`*.pth` 已被 `.gitignore` 排除：克隆后 `uv sync` 重建环境，`main.py` 重新训练生成模型即可。