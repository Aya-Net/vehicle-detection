#!/bin/bash
# 下载 OpenVINO 模型：vehicle-detection + vehicle-reid
# 需要先安装：pip install openvino openvino-dev
set -e

# vehicle-reid
CACHE_REID="${HOME}/.cache/vehicle-reid"
mkdir -p "$CACHE_REID"
omz_downloader --name vehicle-reid-0001 -o "$CACHE_REID"
omz_converter --name vehicle-reid-0001 -d "$CACHE_REID"
echo "vehicle-reid 已保存到: $CACHE_REID"

# vehicle-detection
CACHE_DET="${HOME}/.cache/vehicle-detection"
mkdir -p "$CACHE_DET"
omz_downloader --name vehicle-detection-0201 -o "$CACHE_DET"
omz_converter --name vehicle-detection-0201 -d "$CACHE_DET"
echo "vehicle-detection 已保存到: $CACHE_DET"
find "$CACHE_DET" -name "*.xml" 2>/dev/null || true
