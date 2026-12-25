import json
import sys
from pathlib import Path

from PIL import Image
from torchvision import datasets

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "download_mnist_digits_config.json"

DEFAULT_CONFIG = {
    "paths": {
        "data_root": str(SCRIPT_DIR / "mnist_data"),
        "output_dir": str(SCRIPT_DIR / "digit_images"),
    },
    "download": {
        "train": True,
    },
    "export": {
        "samples_per_digit": 1,
        "scale": 10,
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
    data_root = config["paths"]["data_root"]
    output_dir = Path(config["paths"]["output_dir"])
    per_digit = config["export"]["samples_per_digit"]
    scale = config["export"]["scale"]

    output_dir.mkdir(parents=True, exist_ok=True)

    # 不加 transform，取出的就是原始 PIL 图片，方便直接存成 PNG
    dataset = datasets.MNIST(
        root=data_root,
        train=config["download"]["train"],
        download=True,
    )

    saved_count = {digit: 0 for digit in range(10)}
    for image, label in dataset:
        if saved_count[label] >= per_digit:
            continue
        if scale != 1:
            # 放大用最近邻插值，保留原始像素颗粒，看得清 28x28 的点阵
            image = image.resize(
                (image.width * scale, image.height * scale), Image.NEAREST
            )
        name = f"digit_{label}_{saved_count[label]}.png"
        image.save(output_dir / name)
        saved_count[label] += 1
        print(f"Saved: {output_dir / name}")
        if all(count >= per_digit for count in saved_count.values()):
            break

    print(f"Done. Images saved to: {output_dir}")


if __name__ == "__main__":
    main()