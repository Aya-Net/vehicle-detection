# 车辆多图编码与视频搜索

通过若干张**同一车辆**的参考图，对该车辆进行 embedding 编码（无需训练），支持同时编码多辆车，并在目标视频中搜索并框选出这些特定车辆，输出新视频。

## 流程概览

1. **编码阶段**：输入多张同一车辆的图片 → 检测车辆区域 → 提取 embedding → 多图取平均作为该车的特征
2. **搜索阶段**：在目标视频中逐帧检测车辆 → 提取每辆车的 embedding → 与编码库比对（余弦相似度）→ 超过阈值则框选
3. **输出**：将匹配到的车辆用彩色框标出，写入新视频

## 安装

```bash
pip install -r requirements.txt
```

## 模型（全 OpenVINO，无 YOLO）

- **vehicle-detection-0201**：车辆检测，输出边界框
- **vehicle-reid-0001**：车辆 embedding，512 维

```bash
pip install openvino openvino-dev
./download_models.sh
```

或手动：

```bash
omz_downloader --name vehicle-detection-0201 -o ~/.cache/vehicle-detection
omz_converter --name vehicle-detection-0201 -d ~/.cache/vehicle-detection
omz_downloader --name vehicle-reid-0001 -o ~/.cache/vehicle-reid
omz_converter --name vehicle-reid-0001 -d ~/.cache/vehicle-reid
```

## 使用

### 命令行

```bash
python run.py \
  --refs "目标车A:refs/car_a_1.jpg,refs/car_a_2.jpg" \
         "目标车B:refs/car_b_1.jpg" \
  --video input.mp4 \
  --output output_matched.mp4 \
  --threshold 0.5 \
  --show-all
```

- `--refs`：每辆车格式为 `label:img1.jpg,img2.jpg,...`，可多辆
- `--video`：待搜索视频
- `--output`：输出视频路径
- `--threshold`：相似度阈值 (0~1)，高于此值视为匹配
- `--show-all`：同时绘制所有检测到的车辆（灰色）
- `--from-crops`：参考图已是车辆裁剪图，不做检测
- `--embed auto|openvino|pytorch`：embedding 后端（默认 openvino）

### Python API

```python
from src.searcher import VehicleSearcher

searcher = VehicleSearcher(embed_backend="auto", match_threshold=0.5)

# 添加待搜索车辆
searcher.add_vehicle("目标车A", ["refs/car_a_1.jpg", "refs/car_a_2.jpg"])
searcher.add_vehicle("目标车B", ["refs/car_b_1.jpg"], color=(0, 255, 0))

# 在视频中搜索并输出
searcher.search_in_video("input.mp4", "output.mp4", show_all_vehicles=True)
```

## 目录结构

```
vehicle-detection/
├── src/
│   ├── detector.py    # OpenVINO vehicle-detection 车辆检测
│   ├── embedding.py   # OpenVINO vehicle-reid 嵌入
│   └── searcher.py    # 主流程
├── run.py             # CLI 入口
├── example_image.py   # 图片搜索示例
├── example_video.py   # 视频搜索示例
├── download_models.sh # 下载 vehicle-detection + vehicle-reid
├── requirements.txt
└── README.md
```

## 使用建议

1. **参考图**：每辆车建议 2–5 张不同角度的图，可提高 embedding 稳健性
2. **阈值**：`--threshold` 过高易漏检，过低易误检，可按实际效果微调（0.4–0.7）
3. **性能**：全 OpenVINO 推理，适合 CPU 或 Intel GPU 加速
