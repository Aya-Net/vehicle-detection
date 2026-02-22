#!/usr/bin/env python3
"""
视频搜索示例：从 refs/ 加载待搜索车辆，在 test.MOV 中框选匹配车辆，输出 mp4（无声音）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.searcher import VehicleSearcher


def main():
    refs_dir = Path("refs")
    if not refs_dir.exists():
        raise SystemExit("refs/ 目录不存在，请将待搜索车辆的参考图放入 refs/<车牌>/ 下")

    searcher = VehicleSearcher(
        embed_backend="openvino",  # openvino | pytorch | pytorch_mps | auto
        match_threshold=0.35,
    )

    for label_dir in sorted(refs_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        images = list(label_dir.glob("*.[jJ][pP][gG]")) + list(label_dir.glob("*.[jJ][pP][eE][gG]"))
        if not images:
            continue
        searcher.add_vehicle(label, [str(p) for p in images])
        print(f"已编码: {label} ({len(images)} 张)")

    if not searcher._embeddings:
        raise SystemExit("未加载到任何车辆，请检查 refs/ 结构")

    input_video = Path("test.MOV")
    output_video = Path("test_output.mp4")
    if not input_video.exists():
        raise SystemExit(f"找不到 {input_video}")

    print(f"正在处理视频: {input_video}")
    searcher.search_in_video(
        input_video,
        output_video,
        show_all_vehicles=False,
        output_frame_idx=1000,  # 输出第 0 帧（无框）供标定用；None 不输出
    )
    print(f"已输出: {output_video}（无声音）")


if __name__ == "__main__":
    main()
