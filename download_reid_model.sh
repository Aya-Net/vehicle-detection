#!/bin/bash
# 下载 OpenVINO vehicle-reid-0001 模型（推荐用于更高精度）
# 需要先安装：pip install openvino openvino-dev
set -e
CACHE_DIR="${HOME}/.cache/vehicle-reid"
mkdir -p "$CACHE_DIR"
cd "$CACHE_DIR"
omz_downloader --name vehicle-reid-0001 -o .
omz_converter --name vehicle-reid-0001 -d .
# 模型通常在 public/vehicle-reid-0001/ 或 vehicle-reid-0001/
echo "模型已保存到: $CACHE_DIR"
ls -la "$CACHE_DIR" 2>/dev/null || true
find "$CACHE_DIR" -name "*.xml" 2>/dev/null || true
