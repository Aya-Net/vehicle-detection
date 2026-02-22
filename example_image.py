#!/usr/bin/env python3
"""
图片搜索示例：从 refs/ 加载待搜索车辆，在 test.JPG 中框选匹配车辆
refs/ 目录结构：每辆车一个子文件夹，文件夹名为车牌/标签，内含该车多张参考图
"""
import sys
from pathlib import Path

# 确保项目根目录在 path 中，避免 No module named 'src.embedding'
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.searcher import VehicleSearcher


def main():
    refs_dir = Path("refs")
    if not refs_dir.exists():
        raise SystemExit("refs/ 目录不存在，请将待搜索车辆的参考图放入 refs/<车牌>/ 下")

    searcher = VehicleSearcher(
        embed_backend="openvino",  # openvino | pytorch | pytorch_mps | auto
        match_threshold=0.35,  # 容错率：降低阈值接受更多潜在匹配
    )

    # 从 refs/ 下每个子文件夹加载一辆车
    for label_dir in sorted(refs_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        images = list(label_dir.glob("*.[jJ][pP][gG]")) + list(label_dir.glob("*.[jJ][pP][eE][gG]"))
        if not images:
            print(f"跳过 {label}: 无图片")
            continue
        searcher.add_vehicle(label, [str(p) for p in images])
        print(f"已编码: {label} ({len(images)} 张)")

    if not searcher._embeddings:
        raise SystemExit("未加载到任何车辆，请检查 refs/ 结构")

    # 在 test.JPG 中搜索并输出
    input_img = Path("test.JPG")
    output_img = Path("test_output.jpg")
    if not input_img.exists():
        raise SystemExit(f"找不到 {input_img}")

    print(f"正在搜索: {input_img}")
    searcher.search_in_image(
        input_img,
        output_img,
        show_all_vehicles=False,
    )
    print(f"已输出: {output_img}")


if __name__ == "__main__":
    main()
