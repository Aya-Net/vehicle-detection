#!/usr/bin/env python3
"""
在地图上按顺序标点，连线并保存为 route_points.json，供 web_demo 导航演示使用。
坐标系与 map.png 像素一致（左上角为原点）。
路线横平竖直：根据方向吸附——点偏上/下则吸附到正上/正下（垂直线段），偏左/右则吸附到正左/正右（水平线段）。
支持拖动已有端点调整位置。
"""
import json
import os
import sys

try:
    import pygame
except ImportError:
    print("请安装 pygame: pip install pygame")
    sys.exit(1)

# 使用 web_demo/data/map.png
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
MAP_PATH = os.path.join(DATA_DIR, "map.png")
OUTPUT_PATH = os.path.join(DATA_DIR, "route_points.json")

MAX_WINDOW = 1200
BG = (40, 44, 52)
LINE_COLOR = (66, 133, 244)
LINE_WIDTH = 4
POINT_R = 10
DRAG_HIT_R = 18  # 屏幕距离，用于判定拖动
POINT_COLOR = (66, 133, 244)
POINT_BORDER = (255, 255, 255)
FONT_SIZE = 18
HINT_COLOR = (200, 200, 200)


def _segment_is_horizontal_from_pts(a, b):
    """根据两点判断线段更偏水平（同 y）还是垂直（同 x）。偏上下 -> 垂直；偏左右 -> 水平。"""
    dx = abs(b[0] - a[0])
    dy = abs(b[1] - a[1])
    return dx >= dy  # 水平位移更大则为水平段（吸附到正左/正右）


def add_point_axis_aligned(points, map_x, map_y):
    """按方向吸附添加一点：偏上/下则正上正下（垂直线段），偏左/右则正左正右（水平线段）。"""
    if not points:
        return [(map_x, map_y)]
    px, py = points[-1]
    # 偏上下：|dy| > |dx| -> 垂直线段，新点 (prev_x, new_y)
    # 偏左右：|dx| >= |dy| -> 水平线段，新点 (new_x, prev_y)
    if abs(map_y - py) > abs(map_x - px):
        return points + [(px, map_y)]
    else:
        return points + [(map_x, py)]


def drag_point(points, drag_index, map_x, map_y):
    """拖动时保持该段横平竖直：根据当前段是水平还是垂直，只改一个轴。"""
    if not points or drag_index < 0 or drag_index >= len(points):
        return list(points)
    n = len(points)
    pts = [list(p) for p in points]

    if drag_index == 0:
        if n == 1:
            pts[0] = [map_x, map_y]
        else:
            # 段 0->1：按当前几何判断水平/垂直
            if _segment_is_horizontal_from_pts(pts[0], pts[1]):
                pts[0] = [map_x, pts[1][1]]
            else:
                pts[0] = [pts[1][0], map_y]
        return pts

    if drag_index == n - 1:
        if n == 1:
            pts[0] = [map_x, map_y]
        else:
            if _segment_is_horizontal_from_pts(pts[n - 2], pts[n - 1]):
                pts[n - 1] = [map_x, pts[n - 2][1]]
            else:
                pts[n - 1] = [pts[n - 2][0], map_y]
        return pts

    # 中间点：保持 (i-1)->i 段方向，拖动时只沿该段方向移动
    i = drag_index
    if _segment_is_horizontal_from_pts(pts[i - 1], pts[i]):
        pts[i] = [map_x, pts[i - 1][1]]
        pts[i + 1] = [map_x, pts[i + 1][1]]
    else:
        pts[i] = [pts[i - 1][0], map_y]
        pts[i - 1] = [pts[i - 1][0], map_y]
    return pts


def load_and_snap_axis(path):
    """加载 JSON，按方向吸附为横平竖直：每段根据该点相对上一点的偏向决定正上/正下或正左/正右。"""
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return []
    if not raw or not isinstance(raw, list):
        return []
    out = []
    for i, p in enumerate(raw):
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = float(p[0]), float(p[1])
        elif isinstance(p, dict) and "x" in p and "y" in p:
            x, y = float(p["x"]), float(p["y"])
        else:
            continue
        if i == 0:
            out.append((x, y))
        else:
            px, py = out[-1]
            if abs(y - py) > abs(x - px):
                out.append((px, y))
            else:
                out.append((x, py))
    return out


def hit_test(points, map_x, map_y, scale_x, scale_y):
    """返回距离 (map_x, map_y) 最近的点索引，距离按屏幕像素。"""
    if not points:
        return -1
    best_i = -1
    best_d = DRAG_HIT_R ** 2
    for i, (mx, my) in enumerate(points):
        sx = mx * scale_x
        sy = my * scale_y
        dx = map_x * scale_x - sx
        dy = map_y * scale_y - sy
        d2 = dx * dx + dy * dy
        if d2 < best_d:
            best_d = d2
            best_i = i
    return best_i


def main():
    if not os.path.isfile(MAP_PATH):
        print(f"未找到地图: {MAP_PATH}")
        sys.exit(1)

    pygame.init()
    pygame.display.set_caption("路线标点 — 按方向吸附（偏上下→正上下，偏左右→正左右）| 拖动调整 | S 保存 | Q 退出")

    img = pygame.image.load(MAP_PATH)
    img_w, img_h = img.get_size()
    scale = min(MAX_WINDOW / img_w, MAX_WINDOW / img_h, 1.0)
    win_w = int(img_w * scale)
    win_h = int(img_h * scale)
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    font = pygame.font.Font(None, FONT_SIZE * 2)

    points = load_and_snap_axis(OUTPUT_PATH)
    drag_index = -1
    running = True
    scale_x = win_w / img_w
    scale_y = win_h / img_h

    def to_map(screen_x, screen_y):
        mx = screen_x / scale_x
        my = screen_y / scale_y
        return (max(0, min(img_w, mx)), max(0, min(img_h, my)))

    def to_screen(map_x, map_y):
        return (map_x * scale_x, map_y * scale_y)

    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    mx, my = to_map(e.pos[0], e.pos[1])
                    hit = hit_test(points, mx, my, scale_x, scale_y)
                    if hit >= 0:
                        drag_index = hit
                    else:
                        points = add_point_axis_aligned(points, mx, my)
            elif e.type == pygame.MOUSEBUTTONUP:
                if e.button == 1:
                    drag_index = -1
            elif e.type == pygame.MOUSEMOTION:
                if drag_index >= 0 and points:
                    mx, my = to_map(e.pos[0], e.pos[1])
                    pts = drag_point(points, drag_index, mx, my)
                    points = [(p[0], p[1]) for p in pts]
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_BACKSPACE and points and drag_index < 0:
                    points.pop()
                elif e.key == pygame.K_s:
                    os.makedirs(DATA_DIR, exist_ok=True)
                    out = [[round(p[0], 2), round(p[1], 2)] for p in points]
                    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                        json.dump(out, f, ensure_ascii=False, indent=2)
                    print(f"已保存 {len(out)} 个点 -> {OUTPUT_PATH}")
                elif e.key == pygame.K_q:
                    running = False
            elif e.type == pygame.VIDEORESIZE:
                win_w, win_h = e.w, e.h
                scale_x = win_w / img_w
                scale_y = win_h / img_h
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
                drag_index = -1

        screen.fill(BG)
        screen.blit(pygame.transform.smoothscale(img, (win_w, win_h)), (0, 0))

        if len(points) >= 2:
            for i in range(len(points) - 1):
                a = to_screen(points[i][0], points[i][1])
                b = to_screen(points[i + 1][0], points[i + 1][1])
                pygame.draw.line(screen, LINE_COLOR, a, b, LINE_WIDTH)

        for i, (mx, my) in enumerate(points):
            sx, sy = to_screen(mx, my)
            pygame.draw.circle(screen, POINT_BORDER, (int(sx), int(sy)), POINT_R + 2)
            pygame.draw.circle(screen, POINT_COLOR, (int(sx), int(sy)), POINT_R)
            if font:
                lbl = font.render(str(i + 1), True, (255, 255, 255))
                screen.blit(lbl, (int(sx) + POINT_R, int(sy) - 8))

        hint = "按方向吸附：偏上/下→正上下，偏左/右→正左右 | 点击添加 | 拖动点 | Backspace 撤销 | S 保存 | Q 退出"
        if points:
            hint += f"  | 共 {len(points)} 个点"
        text = font.render(hint, True, HINT_COLOR)
        screen.blit(text, (10, win_h - 28))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
