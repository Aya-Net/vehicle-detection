#!/usr/bin/env python3
"""
示例：通过 Python API 使用车辆搜索
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.searcher import VehicleSearcher


def main():
    # 创建搜索器（embed_backend: auto 会优先尝试 OpenVINO，失败则用 PyTorch）
    searcher = VehicleSearcher(
        embed_backend="auto",
        match_threshold=0.5,
    )

    # 添加待搜索车辆：每辆车用多张图片（同一辆车），取平均 embedding
    # 方式 1：整图包含车辆，自动检测并裁剪
    searcher.add_vehicle(
        label="目标车A",
        image_paths=["refs/car_a_1.jpg", "refs/car_a_2.jpg", "refs/car_a_3.jpg"],
    )

    # 方式 2：多辆车
    searcher.add_vehicle(
        label="目标车B",
        image_paths=["refs/car_b_1.jpg", "refs/car_b_2.jpg"],
        color=(0, 255, 0),  # BGR 绿色
    )

    # 方式 3：参考图本身已是车辆裁剪图
    # searcher.add_vehicle("目标车C", ["refs/car_c_crop.jpg"], from_crops=True)

    # 在视频中搜索并输出
    searcher.search_in_video(
        video_path="input_video.mp4",
        output_path="output_matched.mp4",
        show_all_vehicles=True,  # 同时显示所有检测到的车辆（灰色）
    )


if __name__ == "__main__":
    main()
