import json
import sys
from pathlib import Path

import torch

from main import DigitDataset, QYnet

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "infer_config.json"

DEFAULT_CONFIG = {
    "paths": {
        "image_dir": str(SCRIPT_DIR / "digit_images"),
        "model_path": str(SCRIPT_DIR / "qynet.pth"),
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


def main():
    config = load_config()
    image_dir = config["paths"]["image_dir"]
    model_path = Path(config["paths"]["model_path"])

    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        print("Please run main.py to train and save the model first.")
        sys.exit(1)

    # 1. 加载数据集（只做推理，不需要 DataLoader）
    dataset = DigitDataset(image_dir)
    print(f"Dataset loaded: {len(dataset)} images from {image_dir}")

    # 2. 创建模型并加载训练好的参数
    model = QYnet()
    state_dict = torch.load(model_path, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"Model loaded: {model_path}")

    # 3. 推理模式：eval 切换层的行为，no_grad 不建计算图、不算梯度
    model.eval()
    correct = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            image, label = dataset[i]

            # 增加 batch 维度
            image = image.unsqueeze(0)

            # 前向传播，取最大得分对应的数字
            output = model(image)
            prediction = output.argmax(dim=1).item()
            correct += int(prediction == label)

            print(f"True: {label}, Pred: {prediction}")

    print(f"Accuracy: {correct}/{len(dataset)}")


if __name__ == "__main__":
    main()