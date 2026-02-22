"""
车辆检测模块：使用 OpenVINO vehicle-detection 检测车辆（与 vehicle-reid 配套）
"""
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# OpenVINO
try:
    try:
        from openvino.runtime.ie_api import Core
    except (ImportError, AttributeError):
        from openvino.runtime import Core
    HAS_OPENVINO = True
except (ImportError, AttributeError):
    HAS_OPENVINO = False

DET_INPUT_SIZE = 384


def _find_vehicle_det_model(model_dir: Optional[Path] = None) -> Path:
    """查找 vehicle-detection-0201 模型"""
    candidates = []
    if model_dir:
        candidates.append(Path(model_dir))
    base = Path.home() / ".cache" / "vehicle-detection"
    candidates.extend([
        base,
        base / "vehicle-detection-0201",
        base / "intel" / "vehicle-detection-0201",
        base / "intel" / "vehicle-detection-0201" / "FP32",
    ])
    for d in candidates:
        d = Path(d)
        xml_path = d / "vehicle-detection-0201.xml"
        bin_path = d / "vehicle-detection-0201.bin"
        if xml_path.exists() and bin_path.exists():
            return d
    raise FileNotFoundError(
        "未找到 OpenVINO vehicle-detection 模型。请运行：\n"
        "  omz_downloader --name vehicle-detection-0201 -o ~/.cache/vehicle-detection\n"
        "  omz_converter --name vehicle-detection-0201 -d ~/.cache/vehicle-detection"
    )


class VehicleDetector:
    """基于 OpenVINO vehicle-detection-0201 的车辆检测器"""

    def __init__(
        self,
        conf_thresh: float = 0.5,
        model_dir: Optional[str] = None,
    ):
        """
        Args:
            conf_thresh: 置信度阈值
            model_dir: 模型目录，None 时自动查找
        """
        if not HAS_OPENVINO:
            raise ImportError("需要安装 openvino: pip install openvino openvino-dev")
        model_dir = _find_vehicle_det_model(Path(model_dir) if model_dir else None)
        xml_path = model_dir / "vehicle-detection-0201.xml"
        core = Core()
        self.model = core.compile_model(core.read_model(str(xml_path)), "CPU")
        self.out_name = next(iter(self.model.outputs))
        self.conf_thresh = conf_thresh

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        检测图像中的车辆，返回边界框列表

        Returns:
            List of (x1, y1, x2, y2, conf)，左上右下像素坐标
        """
        h, w = image.shape[:2]
        inp = cv2.resize(image, (DET_INPUT_SIZE, DET_INPUT_SIZE))
        inp = inp.transpose(2, 0, 1)  # HWC -> CHW
        inp = np.expand_dims(inp, axis=0).astype(np.float32)
        out = self.model([inp])[self.out_name]
        # out: 1,1,N,7  [image_id, label, conf, x_min, y_min, x_max, y_max]
        dets = out[0, 0]
        boxes = []
        for d in dets:
            _, label, conf, x_min, y_min, x_max, y_max = d
            if conf < self.conf_thresh:
                continue
            # 坐标是 0~1 归一化，缩放回原图
            x1 = int(x_min * w)
            y1 = int(y_min * h)
            x2 = int(x_max * w)
            y2 = int(y_max * h)
            x1, x2 = max(0, min(x1, x2)), max(x1, x2)
            y1, y2 = max(0, min(y1, y2)), max(y1, y2)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, float(conf)))
        return boxes

    def crop_vehicle(self, image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        """根据边界框裁剪车辆区域"""
        x1, y1, x2, y2 = box[:4]
        return image[y1:y2, x1:x2].copy()
