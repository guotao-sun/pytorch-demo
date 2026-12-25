import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "main_config.json"

IMAGE_SIZE = 28

DEFAULT_CONFIG = {
    "paths": {
        "image_dir": str(SCRIPT_DIR / "digit_images"),
        "model_path": str(SCRIPT_DIR / "qynet.pth"),
    },
    "train": {
        "epochs": 100,
        "batch_size": 5,
        "learning_rate": 0.001,
    },
}


def load_config():
    # 首次运行生成默认配置模板，确认后再次运行
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(
            json.dumps(DEFAULT_CONFIG, indent=4), encoding="utf-8"
        )
        print(f"Config template created: {CONFIG_PATH}")
        print("Please review the config, then run this script again.")
        sys.exit(0)
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


# 1. 定义模型结构
class QYnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x


# 2. 自定义数据集
class DigitDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)

        # 扫描 digit_<标签>_<序号>.png，从文件名解析标签，不依赖文件顺序
        self.samples = []
        for path in sorted(self.root_dir.glob("digit_*_*.png")):
            label = int(path.stem.split("_")[1])
            self.samples.append((path, label))

        if not self.samples:
            raise FileNotFoundError(f"No digit images found in: {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        # 读取图片，转换为灰度图
        image = Image.open(image_path).convert("L")

        # 源图是最近邻放大的，用 NEAREST 缩回 28x28 可精确还原原始像素
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)

        # 转换为 Tensor，形状 (1, 28, 28)，像素值归一化到 [0, 1]
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).unsqueeze(0)

        return image, label


def main():
    config = load_config()
    image_dir = config["paths"]["image_dir"]
    model_path = Path(config["paths"]["model_path"])
    epochs = config["train"]["epochs"]
    batch_size = config["train"]["batch_size"]
    learning_rate = config["train"]["learning_rate"]

    # 3. 加载本地图片数据集
    dataset = DigitDataset(image_dir)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"Dataset loaded: {len(dataset)} images from {image_dir}")

    # 4. 创建模型、损失函数、优化器
    model = QYnet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 5. 训练
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            # 清空梯度
            optimizer.zero_grad()

            # 前向传播
            outputs = model(images)

            # 计算损失（CrossEntropyLoss 直接接收原始输出，不需要 softmax）
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()

            # 更新参数
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")

    # 6. 保存模型参数
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Model saved: {model_path}")

    # 7. 创建新模型并加载参数
    new_model = QYnet()
    state_dict = torch.load(model_path, weights_only=True)
    new_model.load_state_dict(state_dict)
    print(f"Model loaded: {model_path}")

    # 8. 使用加载后的模型进行推理
    new_model.eval()
    correct = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            image, label = dataset[i]

            # 增加 batch 维度
            image = image.unsqueeze(0)

            # 模型推理，取最大得分对应的数字
            output = new_model(image)
            prediction = output.argmax(dim=1).item()
            correct += int(prediction == label)

            print(f"True: {label}, Pred: {prediction}")

    print(f"Accuracy: {correct}/{len(dataset)}")


if __name__ == "__main__":
    main()