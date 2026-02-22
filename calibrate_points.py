#!/usr/bin/env python3
"""
双图对应点标定：相机视图 <-> 地图 建立点对应，拟合 Homography 变换矩阵

用法:
  python calibrate_points.py <相机图> <地图图>
  默认: inputs/test_output_frame1000.jpg  inputs/map.tif

操作:
  先点相机图上一处，再点地图上对应位置 → 完成一对
  滚轮 - 缩放当前悬停的图
  右键拖动 - 平移图
  左键点已有红/绿点并拖动 - 移动该点
  Backspace - 删除上一对（或取消待确认的左侧点）
  S - 保存对应关系 + 变换矩阵（保存后进入预览：地图采样点 → 相机对应点）
  R - 清空全部
  Q / ESC - 退出
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pygame


def load_image_as_surface(path: Path) -> tuple:
    """用 OpenCV 加载（支持 tif），转为 pygame Surface，返回 (surface, 原始尺寸)"""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"无法加载: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
    return surf, (w, h)


def screen_to_image(
    sx: int, sy: int,
    rect: pygame.Rect, img_size: tuple, base_size: tuple,
    zoom: float, pan: tuple[float, float],
) -> tuple:
    iw, ih = img_size
    bw, bh = base_size
    rx, ry = rect.topleft
    px, py = pan
    lx = px + (sx - rx)
    ly = py + (sy - ry)
    base_x = lx / zoom
    base_y = ly / zoom
    ix = int(base_x * iw / bw)
    iy = int(base_y * ih / bh)
    ix = max(0, min(iw - 1, ix))
    iy = max(0, min(ih - 1, iy))
    return (ix, iy)


def image_to_screen(
    ix: int, iy: int,
    rect: pygame.Rect, img_size: tuple, base_size: tuple,
    zoom: float, pan: tuple[float, float],
) -> tuple:
    iw, ih = img_size
    bw, bh = base_size
    rx, ry = rect.topleft
    px, py = pan
    base_x = ix * bw / iw
    base_y = iy * bh / ih
    zx = base_x * zoom
    zy = base_y * zoom
    sx = rx + zx - px
    sy = ry + zy - py
    return (int(sx), int(sy))


def main():
    parser = argparse.ArgumentParser(description="相机图与地图对应点标定，输出 Homography 矩阵")
    parser.add_argument(
        "camera",
        type=str,
        nargs="?",
        default="inputs/test_output_frame1000.jpg",
        help="相机视图",
    )
    parser.add_argument(
        "map_img",
        type=str,
        nargs="?",
        default="inputs/map.tif",
        help="地图图",
    )
    parser.add_argument("-o", "--output", type=str, default=None, help="输出前缀（默认 inputs/calibration）")
    args = parser.parse_args()

    cam_path = Path(args.camera)
    map_path = Path(args.map_img)
    if not cam_path.exists():
        print(f"错误: 不存在 {cam_path}")
        sys.exit(1)
    if not map_path.exists():
        print(f"错误: 不存在 {map_path}")
        sys.exit(1)

    pygame.init()
    screen_w, screen_h = 1400, 800
    screen = pygame.display.set_mode((screen_w, screen_h), pygame.RESIZABLE)
    pygame.display.set_caption("双图标定 | 滚轮缩放 右键拖动 | Backspace删上一对 S保存 R清空")

    cam_surf, cam_size = load_image_as_surface(cam_path)
    map_surf, map_size = load_image_as_surface(map_path)

    half_w = screen_w // 2
    pad = 10

    def fit_rects():
        left_w = half_w - pad * 2
        right_w = screen_w - half_w - pad * 2
        avail_h = screen_h - 60

        # 左右各自填满所在半屏（cover：缩放至覆盖，可能裁剪边缘）
        rl = max(left_w / cam_size[0], avail_h / cam_size[1])
        rr = max(right_w / map_size[0], avail_h / map_size[1])
        cw = max(1, int(cam_size[0] * rl))
        ch = max(1, int(cam_size[1] * rl))
        mw = max(1, int(map_size[0] * rr))
        mh = max(1, int(map_size[1] * rr))

        cam_rect = pygame.Rect(pad, pad, left_w, avail_h)
        map_rect = pygame.Rect(half_w + pad, pad, right_w, avail_h)
        return (
            pygame.transform.smoothscale(cam_surf, (cw, ch)),
            cam_rect,
            (cw, ch),
            pygame.transform.smoothscale(map_surf, (mw, mh)),
            map_rect,
            (mw, mh),
        )

    scaled_cam, cam_rect, cam_base, scaled_map, map_rect, map_base = fit_rects()

    # 初始 pan 使图片居中（cover 模式下图大于视口）
    cam_pan = (max(0, (cam_base[0] - cam_rect.w) / 2), max(0, (cam_base[1] - cam_rect.h) / 2))
    map_pan = (max(0, (map_base[0] - map_rect.w) / 2), max(0, (map_base[1] - map_rect.h) / 2))
    cam_zoom, map_zoom = 1.0, 1.0
    drag: str | None = None  # "cam" | "map" | None  (图平移)
    drag_start: tuple[int, int] = (0, 0)
    point_drag: tuple[int | str, str] | None = None  # (pair_idx 或 "pending", "cam"|"map")

    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []  # [(cam_x,cam_y), (map_x,map_y)]
    pending_cam: tuple[int, int] | None = None
    preview_mode = False
    H_preview = None
    H_inv_preview = None
    sampled_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []  # [(cam_pt), (map_pt)]
    running = True

    def hit_cam_point(sx: int, sy: int, radius: int = 18) -> tuple[int | str, str] | None:
        for i, ((cx, cy), _) in enumerate(pairs):
            sc = image_to_screen(cx, cy, cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
            if (sx - sc[0]) ** 2 + (sy - sc[1]) ** 2 <= radius**2:
                return (i, "cam")
        if pending_cam:
            sc = image_to_screen(pending_cam[0], pending_cam[1], cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
            if (sx - sc[0]) ** 2 + (sy - sc[1]) ** 2 <= radius**2:
                return ("pending", "cam")
        return None

    def hit_map_point(sx: int, sy: int, radius: int = 18) -> tuple[int, str] | None:
        for i, (_, (mx, my)) in enumerate(pairs):
            sm = image_to_screen(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
            if (sx - sm[0]) ** 2 + (sy - sm[1]) ** 2 <= radius**2:
                return (i, "map")
        return None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                screen_w, screen_h = event.w, event.h
                half_w = screen_w // 2
                screen = pygame.display.set_mode((screen_w, screen_h), pygame.RESIZABLE)
                scaled_cam, cam_rect, cam_base, scaled_map, map_rect, map_base = fit_rects()
                cam_zoom, map_zoom = 1.0, 1.0
                cam_pan = (max(0, (cam_base[0] - cam_rect.w) / 2), max(0, (cam_base[1] - cam_rect.h) / 2))
                map_pan = (max(0, (map_base[0] - map_rect.w) / 2), max(0, (map_base[1] - map_rect.h) / 2))
                drag = None
                point_drag = None
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                scale = 1.15 if event.y > 0 else 1 / 1.15
                if cam_rect.collidepoint(mx, my):
                    z_old = cam_zoom
                    cam_zoom = max(0.2, min(8.0, cam_zoom * scale))
                    k = cam_zoom / z_old
                    px, py = cam_pan
                    lx, ly = mx - cam_rect.x, my - cam_rect.y
                    cam_pan = ((px + lx) * k - lx, (py + ly) * k - ly)
                elif map_rect.collidepoint(mx, my):
                    z_old = map_zoom
                    map_zoom = max(0.2, min(8.0, map_zoom * scale))
                    k = map_zoom / z_old
                    px, py = map_pan
                    lx, ly = mx - map_rect.x, my - map_rect.y
                    map_pan = ((px + lx) * k - lx, (py + ly) * k - ly)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1 and preview_mode and H_preview is not None and H_inv_preview is not None:
                    mx, my = event.pos
                    if cam_rect.collidepoint(mx, my):
                        cx, cy = screen_to_image(mx, my, cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                        pt_arr = np.float32([[[cx, cy]]])
                        map_pt = cv2.perspectiveTransform(pt_arr, H_preview)
                        mx_out, my_out = float(map_pt[0, 0, 0]), float(map_pt[0, 0, 1])
                        sampled_pairs.append(((float(cx), float(cy)), (mx_out, my_out)))
                    elif map_rect.collidepoint(mx, my):
                        map_x, map_y = screen_to_image(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
                        pt_arr = np.float32([[[map_x, map_y]]])
                        cam_pt = cv2.perspectiveTransform(pt_arr, H_inv_preview)
                        cx_out, cy_out = float(cam_pt[0, 0, 0]), float(cam_pt[0, 0, 1])
                        sampled_pairs.append(((cx_out, cy_out), (float(map_x), float(map_y))))
                elif event.button == 1 and not preview_mode:
                    mx, my = event.pos
                    if point_drag is None:
                        hit = hit_cam_point(mx, my) if cam_rect.collidepoint(mx, my) else (hit_map_point(mx, my) if map_rect.collidepoint(mx, my) else None)
                        if hit is not None:
                            point_drag = hit
                        elif cam_rect.collidepoint(mx, my):
                            pt = screen_to_image(mx, my, cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                            pending_cam = pt
                        elif map_rect.collidepoint(mx, my):
                            pt = screen_to_image(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
                            if pending_cam is not None:
                                pairs.append((pending_cam, pt))
                                pending_cam = None
                elif event.button == 3:
                    mx, my = event.pos
                    if cam_rect.collidepoint(mx, my):
                        drag = "cam"
                        drag_start = (mx, my)
                    elif map_rect.collidepoint(mx, my):
                        drag = "map"
                        drag_start = (mx, my)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1 and not preview_mode:
                    point_drag = None
                elif event.button == 3:
                    drag = None
            elif event.type == pygame.MOUSEMOTION:
                if point_drag is not None and not preview_mode:
                    idx, side = point_drag
                    mx, my = event.pos
                    if side == "cam" and cam_rect.collidepoint(mx, my):
                        pt = screen_to_image(mx, my, cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                        if idx == "pending":
                            pending_cam = pt
                        else:
                            pairs[idx] = (pt, pairs[idx][1])
                    elif side == "map" and map_rect.collidepoint(mx, my):
                        pt = screen_to_image(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
                        pairs[idx] = (pairs[idx][0], pt)
                elif drag:
                    dx = event.pos[0] - drag_start[0]
                    dy = event.pos[1] - drag_start[1]
                    drag_start = event.pos
                    if drag == "cam":
                        cam_pan = (cam_pan[0] - dx, cam_pan[1] - dy)
                    else:
                        map_pan = (map_pan[0] - dx, map_pan[1] - dy)
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    if preview_mode and sampled_pairs:
                        out_prefix = Path(args.output or "inputs/calibration")
                        out_dir = out_prefix.parent
                        out_stem = out_prefix.stem if out_prefix.suffix else out_prefix.name
                        out_dir.mkdir(parents=True, exist_ok=True)
                        sample_path = out_dir / (out_stem + "_sampled_map_to_cam.txt")
                        with open(sample_path, "w", encoding="utf-8") as f:
                            f.write("# camera_x, camera_y, map_x, map_y (左图点→右图对应 / 右图点→左图对应)\n")
                            for (cx, cy), (mx, my) in sampled_pairs:
                                f.write(f"{cx:.2f},{cy:.2f},{mx:.2f},{my:.2f}\n")
                        print(f"已保存预览对应点: {sample_path} ({len(sampled_pairs)} 点)")
                    running = False
                elif event.key == pygame.K_BACKSPACE:
                    if preview_mode:
                        if sampled_pairs:
                            sampled_pairs.pop()
                    elif not preview_mode:
                        if pending_cam is not None:
                            pending_cam = None
                        elif pairs:
                            pairs.pop()
                        point_drag = None
                elif event.key == pygame.K_r and not preview_mode:
                    pairs.clear()
                    pending_cam = None
                    point_drag = None
                elif event.key == pygame.K_s:
                    if len(pairs) < 4:
                        print("至少需要 4 对点才能拟合 Homography")
                    else:
                        out_prefix = Path(args.output or "inputs/calibration")
                        cam_pts = np.float32([[p[0][0], p[0][1]] for p in pairs])
                        map_pts = np.float32([[p[1][0], p[1][1]] for p in pairs])
                        H, mask = cv2.findHomography(cam_pts, map_pts, cv2.RANSAC, 5.0)
                        out_dir = out_prefix.parent
                        out_stem = out_prefix.stem if out_prefix.suffix else out_prefix.name
                        out_dir.mkdir(parents=True, exist_ok=True)
                        txt_path = out_dir / (out_stem + "_points.txt")
                        with open(txt_path, "w", encoding="utf-8") as f:
                            f.write("# camera_x, camera_y, map_x, map_y\n")
                            for (cx, cy), (mx, my) in pairs:
                                f.write(f"{cx},{cy},{mx},{my}\n")
                        npy_path = out_dir / (out_stem + "_homography.npy")
                        np.save(npy_path, H)
                        np_txt = out_dir / (out_stem + "_homography.txt")
                        np.savetxt(np_txt, H, fmt="%.8f")
                        print(f"已保存对应点: {txt_path}")
                        print(f"已保存 Homography: {npy_path} / {np_txt}")

                        H_preview = H
                        H_inv_preview = np.linalg.inv(H)
                        sampled_pairs.clear()
                        preview_mode = True
                        print("进入预览：左键点左图→右图对应，点右图→左图对应 | Backspace删上一对 | Q退出并保存")

        screen.fill((40, 40, 40))

        # 绘制缩放平移后的图
        def blit_zoomed(scaled, rect, base, zoom, pan):
            zw = max(1, int(base[0] * zoom))
            zh = max(1, int(base[1] * zoom))
            zoomed = pygame.transform.smoothscale(scaled, (zw, zh))
            px, py = int(pan[0]), int(pan[1])
            screen.set_clip(rect)
            screen.fill((30, 30, 30), rect)
            screen.blit(zoomed, (rect.x - px, rect.y - py))
            screen.set_clip(None)

        blit_zoomed(scaled_cam, cam_rect, cam_base, cam_zoom, cam_pan)
        blit_zoomed(scaled_map, map_rect, map_base, map_zoom, map_pan)

        # 中线
        pygame.draw.line(screen, (80, 80, 80), (half_w, 0), (half_w, screen_h), 2)

        if preview_mode:
            for (cx, cy), (mx, my) in sampled_pairs:
                sc = image_to_screen(int(cx), int(cy), cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                sm = image_to_screen(int(mx), int(my), map_rect, map_size, map_base, map_zoom, map_pan)
                pygame.draw.line(screen, (200, 100, 200), sc, sm, 1)
                pygame.draw.circle(screen, (255, 0, 0), sc, 5)
                pygame.draw.circle(screen, (255, 255, 255), sc, 5, 2)
                pygame.draw.circle(screen, (0, 255, 0), sm, 5)
                pygame.draw.circle(screen, (255, 255, 255), sm, 5, 2)
        else:
            for (cx, cy), (mx, my) in pairs:
                sc = image_to_screen(cx, cy, cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                sm = image_to_screen(mx, my, map_rect, map_size, map_base, map_zoom, map_pan)
                pygame.draw.line(screen, (200, 100, 200), sc, sm, 1)
                pygame.draw.circle(screen, (255, 0, 0), sc, 6)
                pygame.draw.circle(screen, (255, 255, 255), sc, 6, 2)
                pygame.draw.circle(screen, (0, 255, 0), sm, 6)
                pygame.draw.circle(screen, (255, 255, 255), sm, 6, 2)
            if pending_cam is not None:
                sc = image_to_screen(pending_cam[0], pending_cam[1], cam_rect, cam_size, cam_base, cam_zoom, cam_pan)
                pygame.draw.circle(screen, (255, 200, 0), sc, 8)
                pygame.draw.circle(screen, (255, 255, 255), sc, 8, 2)

        font = pygame.font.Font(None, 26)
        hint = "预览：点左图→右图对应，点右图→左图对应 | Backspace删 | Q退出并保存" if preview_mode else ("请在右侧地图点击对应点" if pending_cam else "请在左侧相机图点击")
        if point_drag is not None:
            hint = "拖动点中..."
        elif drag:
            hint = "拖动平移中..."
        cnt = len(sampled_pairs) if preview_mode else len(pairs)
        txt = font.render(f"{'采样' if preview_mode else '对应'}点数: {cnt} | {hint}", True, (220, 220, 220))
        screen.blit(txt, (10, screen_h - 28))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
