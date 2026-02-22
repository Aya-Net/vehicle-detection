#!/usr/bin/env python3
"""
视频播放 + 地图定位：左侧播放视频，右侧显示 map.tif
当播放到有检测的帧时，在视频中用大红点标记检测框底部中间1/4处，在地图中标出对应位置

用法:
  python play_on_map.py [视频路径] [检测txt路径]
  默认: inputs/test_output.mp4  inputs/test_output.txt
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pygame


def load_image_as_surface(path: Path) -> tuple:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"无法加载: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
    return surf, (w, h)


def parse_detections(txt_path: Path) -> dict[int, list[tuple[float, float]]]:
    """
    解析 test_output.txt，返回 {frame_idx: [(pt_x, pt_y), ...]}
    使用检测框底部中间 1/4 区域的中心点：水平居中，竖直在底边往上 1/4 框高
    """
    result: dict[int, list[tuple[float, float]]] = {}
    pat = re.compile(r"frame=(\d+)\s+label=\S+\s+box=(\d+),(\d+),(\d+),(\d+)")
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pat.match(line)
            if m:
                fr = int(m.group(1))
                x1, y1, x2, y2 = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
                cx = (x1 + x2) / 2
                cy = y2 - (y2 - y1) / 4  # 底边往上 1/4 框高
                result.setdefault(fr, []).append((cx, cy))
    return result


def main():
    parser = argparse.ArgumentParser(description="视频播放 + 地图定位")
    parser.add_argument("video", nargs="?", default="inputs/test_output.mp4", help="视频路径")
    parser.add_argument("det_txt", nargs="?", default="inputs/test_output.txt", help="检测记录 txt")
    args = parser.parse_args()

    video_path = Path(args.video)
    txt_path = Path(args.det_txt)
    map_path = Path("inputs/map.tif")
    homography_path = Path("inputs/calibration_homography.npy")

    if not video_path.exists():
        print(f"错误: 视频不存在 {video_path}")
        sys.exit(1)
    if not txt_path.exists():
        print(f"错误: 检测文件不存在 {txt_path}")
        sys.exit(1)
    if not map_path.exists():
        print(f"错误: 地图不存在 {map_path}")
        sys.exit(1)
    if not homography_path.exists():
        print(f"错误: 变换矩阵不存在 {homography_path}")
        sys.exit(1)

    detections = parse_detections(txt_path)
    H = np.load(str(homography_path))
    map_surf, map_size = load_image_as_surface(map_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {video_path}")
        sys.exit(1)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    pygame.init()
    pygame.key.set_repeat(200, 50)  # 长按约200ms后，每50ms重复触发，实现持续上一帧/下一帧
    screen_w, screen_h = 1400, 800
    screen = pygame.display.set_mode((screen_w, screen_h), pygame.RESIZABLE)
    pygame.display.set_caption("视频+地图定位 | 空格暂停 左右键帧 滚轮缩放 右键拖动 | Q退出")

    half_w = screen_w // 2
    pad = 10

    def fit_rects():
        left_w = half_w - pad * 2
        right_w = screen_w - half_w - pad * 2
        avail_h = screen_h - 60
        rl = min(left_w / vid_w, avail_h / vid_h)
        rr = min(right_w / map_size[0], avail_h / map_size[1])
        vw = max(1, int(vid_w * rl))
        vh = max(1, int(vid_h * rl))
        mw = max(1, int(map_size[0] * rr))
        mh = max(1, int(map_size[1] * rr))
        vid_rect = pygame.Rect(pad, pad, left_w, avail_h)
        map_rect = pygame.Rect(half_w + pad, pad, right_w, avail_h)
        return vid_rect, (vw, vh), map_rect, (mw, mh)

    vid_rect, vid_base, map_rect, map_base = fit_rects()
    vid_pan = (max(0, (vid_base[0] - vid_rect.w) / 2), max(0, (vid_base[1] - vid_rect.h) / 2))
    map_pan = (max(0, (map_base[0] - map_rect.w) / 2), max(0, (map_base[1] - map_rect.h) / 2))
    vid_zoom, map_zoom = 1.0, 1.0
    drag = None
    drag_start = (0, 0)

    frame_idx = 0
    paused = False
    clock = pygame.time.Clock()
    frame_interval_ms = 1000.0 / fps if fps > 0 else 40
    last_frame_time = pygame.time.get_ticks()

    def img_to_screen(ix: float, iy: float, rect: pygame.Rect, img_size: tuple, base: tuple, zoom: float, pan: tuple) -> tuple:
        iw, ih = img_size
        bw, bh = base
        rx, ry = rect.topleft
        px, py = pan
        base_x = ix * bw / iw
        base_y = iy * bh / ih
        sx = rx + base_x * zoom - px
        sy = ry + base_y * zoom - py
        return (int(sx), int(sy))

    def blit_zoomed(surf, rect, base, zoom, pan, size_for_scale: tuple):
        zw = max(1, int(base[0] * zoom))
        zh = max(1, int(base[1] * zoom))
        scaled = pygame.transform.smoothscale(surf, (zw, zh))
        px, py = int(pan[0]), int(pan[1])
        screen.set_clip(rect)
        screen.fill((30, 30, 30), rect)
        screen.blit(scaled, (rect.x - px, rect.y - py))
        screen.set_clip(None)

    running = True
    current_frame_bgr = None
    current_frame_surf = None

    def read_frame(i: int) -> pygame.Surface | None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, bgr = cap.read()
        if not ret:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return pygame.surfarray.make_surface(rgb.swapaxes(0, 1))

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                screen_w, screen_h = event.w, event.h
                half_w = screen_w // 2
                screen = pygame.display.set_mode((screen_w, screen_h), pygame.RESIZABLE)
                vid_rect, vid_base, map_rect, map_base = fit_rects()
                vid_pan = (max(0, (vid_base[0] - vid_rect.w) / 2), max(0, (vid_base[1] - vid_rect.h) / 2))
                map_pan = (max(0, (map_base[0] - map_rect.w) / 2), max(0, (map_base[1] - map_rect.h) / 2))
                vid_zoom, map_zoom = 1.0, 1.0
                drag = None
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                scale = 1.15 if event.y > 0 else 1 / 1.15
                if vid_rect.collidepoint(mx, my):
                    z = vid_zoom
                    vid_zoom = max(0.2, min(8.0, vid_zoom * scale))
                    k = vid_zoom / z
                    px, py = vid_pan
                    lx, ly = mx - vid_rect.x, my - vid_rect.y
                    vid_pan = ((px + lx) * k - lx, (py + ly) * k - ly)
                elif map_rect.collidepoint(mx, my):
                    z = map_zoom
                    map_zoom = max(0.2, min(8.0, map_zoom * scale))
                    k = map_zoom / z
                    px, py = map_pan
                    lx, ly = mx - map_rect.x, my - map_rect.y
                    map_pan = ((px + lx) * k - lx, (py + ly) * k - ly)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 3:
                    mx, my = event.pos
                    if vid_rect.collidepoint(mx, my):
                        drag = "vid"
                        drag_start = (mx, my)
                    elif map_rect.collidepoint(mx, my):
                        drag = "map"
                        drag_start = (mx, my)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 3:
                    drag = None
            elif event.type == pygame.MOUSEMOTION:
                if drag:
                    dx = event.pos[0] - drag_start[0]
                    dy = event.pos[1] - drag_start[1]
                    drag_start = event.pos
                    if drag == "vid":
                        vid_pan = (vid_pan[0] - dx, vid_pan[1] - dy)
                    else:
                        map_pan = (map_pan[0] - dx, map_pan[1] - dy)
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_LEFT:
                    frame_idx = max(0, frame_idx - 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    current_frame_surf = read_frame(frame_idx)
                elif event.key == pygame.K_RIGHT:
                    frame_idx = min(total_frames - 1, frame_idx + 1)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    current_frame_surf = read_frame(frame_idx)

        if not paused:
            t = pygame.time.get_ticks()
            if t - last_frame_time >= frame_interval_ms:
                ret, bgr = cap.read()
                if ret:
                    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    current_frame_surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                last_frame_time = t
        else:
            if current_frame_surf is None:
                current_frame_surf = read_frame(frame_idx)

        if current_frame_surf is None:
            current_frame_surf = read_frame(0)

        screen.fill((40, 40, 40))
        vid_scaled = pygame.transform.smoothscale(current_frame_surf, vid_base)
        map_scaled = pygame.transform.smoothscale(map_surf, map_base)
        blit_zoomed(vid_scaled, vid_rect, vid_base, vid_zoom, vid_pan, (vid_w, vid_h))
        blit_zoomed(map_scaled, map_rect, map_base, map_zoom, map_pan, map_size)

        pygame.draw.line(screen, (80, 80, 80), (half_w, 0), (half_w, screen_h), 2)

        pts = detections.get(frame_idx, [])
        for cx, cy in pts:
            pt_cam = np.float32([[[cx, cy]]])
            pt_map = cv2.perspectiveTransform(pt_cam, H)
            mx, my = float(pt_map[0, 0, 0]), float(pt_map[0, 0, 1])
            sc = img_to_screen(cx, cy, vid_rect, (vid_w, vid_h), vid_base, vid_zoom, vid_pan)
            sm = img_to_screen(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
            pygame.draw.circle(screen, (255, 0, 0), sc, 12)
            pygame.draw.circle(screen, (255, 255, 255), sc, 12, 3)
            pygame.draw.circle(screen, (255, 0, 0), sm, 10)
            pygame.draw.circle(screen, (255, 255, 255), sm, 10, 2)
            pygame.draw.line(screen, (200, 100, 200), sc, sm, 2)

        font = pygame.font.Font(None, 28)
        status = "暂停" if paused else "播放"
        txt = font.render(f"帧 {frame_idx}/{total_frames} | 检测 {len(pts)} 个 | {status} | 空格暂停 左右键帧 Q退出", True, (220, 220, 220))
        screen.blit(txt, (10, screen_h - 28))

        pygame.display.flip()
        clock.tick(60)

    cap.release()
    pygame.quit()


if __name__ == "__main__":
    main()
