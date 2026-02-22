#!/usr/bin/env python3
"""
车辆搜索 CLI：从参考图编码多车辆，在视频中搜索并输出框选后的视频
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.searcher import VehicleSearcher


def main():
    parser = argparse.ArgumentParser(
        description="通过参考图编码车辆，在视频中搜索并框选输出"
    )
    parser.add_argument(
        "--refs",
        nargs="+",
        required=True,
        help="参考配置：每辆车用 'label:img1.jpg,img2.jpg' 格式，可多辆",
    )
    parser.add_argument("--video", required=True, help="待搜索视频路径")
    parser.add_argument("--output", "-o", required=True, help="输出视频路径")
    parser.add_argument(
        "--embed",
        choices=["auto", "openvino", "pytorch", "pytorch_mps"],
        default="auto",
        help="Embedding 后端",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="OpenVINO vehicle-reid 模型目录",
    )
    parser.add_argument(
        "--det-model-dir",
        default=None,
        help="OpenVINO vehicle-detection 模型目录",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="相似度匹配阈值 (0~1)，默认 0.5",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="同时绘制所有检测到的车辆（灰色框）",
    )
    parser.add_argument(
        "--from-crops",
        action="store_true",
        help="参考图已是车辆裁剪图，不做检测直接用整图",
    )
    parser.add_argument(
        "--output-frame",
        type=int,
        default=0,
        metavar="N",
        help="输出第 N 帧原图（无框）供标定用，-1 表示不输出",
    )
    args = parser.parse_args()

    searcher = VehicleSearcher(
        embed_backend=args.embed,
        embed_model_dir=args.model_dir,
        match_threshold=args.threshold,
        det_model_dir=args.det_model_dir,
    )

    for spec in args.refs:
        if ":" not in spec:
            raise SystemExit(f"无效参考格式，应为 label:img1.jpg,img2.jpg，得到: {spec}")
        label, paths_str = spec.split(":", 1)
        paths = [p.strip() for p in paths_str.split(",") if p.strip()]
        if not paths:
            raise SystemExit(f"车辆 {label} 未指定图片")
        searcher.add_vehicle(label, paths, from_crops=args.from_crops)
        print(f"已编码车辆: {label} ({len(paths)} 张图)")

    print(f"正在搜索视频: {args.video}")
    searcher.search_in_video(
        args.video,
        args.output,
        show_all_vehicles=args.show_all,
        output_frame_idx=args.output_frame if args.output_frame >= 0 else None,
    )
    print(f"已输出: {args.output}")


if __name__ == "__main__":
    main()
