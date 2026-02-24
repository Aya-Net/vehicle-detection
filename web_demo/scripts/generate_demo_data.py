#!/usr/bin/env python3
"""
生成 Web 演示所需数据：
1. 从 inputs/test_output.txt + 单应矩阵 生成 map_points.json（每帧对应的地图坐标）
2. 将 inputs/map.tif 转为 data/map.png 供浏览器使用

在项目根目录执行: python web_demo/scripts/generate_demo_data.py
"""
import json
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# 项目根目录
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "inputs"
DATA = Path(__file__).resolve().parent.parent / "data"


def load_homography() -> np.ndarray:
    npy_path = INPUTS / "calibration_homography.npy"
    txt_path = INPUTS / "calibration_homography.txt"
    if npy_path.exists():
        return np.load(str(npy_path))
    if txt_path.exists():
        rows = []
        with open(txt_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append([float(x) for x in line.split()])
        return np.array(rows, dtype=np.float64)
    raise FileNotFoundError(f"未找到标定矩阵: {npy_path} 或 {txt_path}")


# 只关注该车辆，仅生成其地图点
FOCUS_LABEL = "Y196M"


def parse_detections(txt_path: Path, focus_label: Optional[str] = FOCUS_LABEL) -> dict[int, list[tuple[float, float]]]:
    result: dict[int, list[tuple[float, float]]] = {}
    pat = re.compile(r"frame=(\d+)\s+label=(\S+)\s+box=(\d+),(\d+),(\d+),(\d+)")
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pat.match(line)
            if m:
                fr = int(m.group(1))
                label = m.group(2)
                if focus_label is not None and label != focus_label:
                    continue
                x1, y1, x2, y2 = int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
                cx = (x1 + x2) / 2
                cy = y2 - (y2 - y1) / 4
                if fr not in result:
                    result[fr] = [(cx, cy)]
    return result


def image_to_map(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    pt = np.array([[x, y, 1.0]], dtype=np.float64)
    pt = pt.T
    out = H @ pt
    w = out[2, 0]
    if abs(w) < 1e-10:
        return (0.0, 0.0)
    return (float(out[0, 0] / w), float(out[1, 0] / w))


def main():
    det_path = INPUTS / "test_output.txt"
    map_tif = INPUTS / "map.png"
    if not det_path.exists():
        print(f"错误: 检测文件不存在 {det_path}")
        sys.exit(1)
    if not map_tif.exists():
        print(f"错误: 地图不存在 {map_tif}")
        sys.exit(1)

    H = load_homography()
    detections = parse_detections(det_path)
    map_points: dict[str, list[list[float]]] = {}
    for frame_idx, pts in detections.items():
        map_points[str(frame_idx)] = [
            list(image_to_map(H, x, y)) for x, y in pts
        ]

    DATA.mkdir(parents=True, exist_ok=True)
    out_json = DATA / "map_points.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(map_points, f, separators=(",", ":"))
    print(f"已生成: {out_json}")

    video_fps = 25.0
    video_path = INPUTS / "test_output.mp4"
    if video_path.exists():
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                vfps = cap.get(cv2.CAP_PROP_FPS)
                if vfps and vfps > 0:
                    video_fps = float(vfps)
                cap.release()
        except Exception:
            pass
    config_path = DATA / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({"fps": video_fps}, f, separators=(",", ":"))
    print(f"已生成: {config_path} (fps={video_fps})")

    try:
        import cv2
        img = cv2.imread(str(map_tif))
        if img is None:
            print("警告: 无法用 OpenCV 读取 map.tif，请手动将 map.tif 转为 PNG 放到 web_demo/data/map.png")
        else:
            map_png = DATA / "map.png"
            cv2.imwrite(str(map_png), img)
            print(f"已生成: {map_png}")
    except Exception as e:
        print(f"警告: 转换地图为 PNG 失败: {e}，请手动将 map.tif 转为 web_demo/data/map.png")


if __name__ == "__main__":
    main()
