"""
车辆 Embedding 模块：将车辆图像编码为向量
使用 OpenVINO vehicle-reid-0001（推荐）和 PyTorch ResNet 备选
"""
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np

# 尝试导入 OpenVINO（兼容不同版本；部分环境 from openvino import Core 会失败）
try:
    try:
        from openvino.runtime.ie_api import Core
    except (ImportError, AttributeError):
        try:
            from openvino.runtime import Core
        except (ImportError, AttributeError):
            from openvino import Core
    HAS_OPENVINO = True
except (ImportError, AttributeError):
    HAS_OPENVINO = False

# PyTorch 备选
try:
    import torch
    from torchvision import transforms
    from torchvision.models import resnet50, ResNet50_Weights
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


EMBED_SIZE = 512
REID_INPUT_SIZE = 208


def _preprocess_reid(crop: np.ndarray, rgb: bool = False) -> np.ndarray:
    """预处理车辆裁剪图：resize 到 208x208，NCHW，ImageNet 归一化"""
    if crop.size == 0:
        return np.zeros((1, 3, REID_INPUT_SIZE, REID_INPUT_SIZE), dtype=np.float32)
    img = cv2.resize(crop, (REID_INPUT_SIZE, REID_INPUT_SIZE))
    if rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img.astype(np.float32) / 255.0 - mean) / std
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2 归一化"""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + 1e-8)


def _find_openvino_reid_model(model_dir: Optional[Union[str, Path]]) -> Path:
    """查找 vehicle-reid-0001 模型目录（omz 会下载到 public/vehicle-reid-0001/FP32 或 FP16）"""
    candidates = []
    if model_dir:
        candidates.append(Path(model_dir))
    base = Path.home() / ".cache" / "vehicle-reid"
    candidates.extend([
        base,
        base / "vehicle-reid-0001",
        base / "public" / "vehicle-reid-0001",
        base / "public" / "vehicle-reid-0001" / "FP32",  # omz_converter 默认输出
        base / "public" / "vehicle-reid-0001" / "FP16",
        Path(".") / "vehicle-reid-0001",
        Path(".") / "public" / "vehicle-reid-0001",
        Path(".") / "public" / "vehicle-reid-0001" / "FP32",
    ])
    for d in candidates:
        d = Path(d)
        if (d / "vehicle-reid-0001.xml").exists() and (d / "vehicle-reid-0001.bin").exists():
            return d
    raise FileNotFoundError(
        "未找到 OpenVINO vehicle-reid-0001 模型。请先运行：\n"
        "  pip install openvino openvino-dev\n"
        "  omz_downloader --name vehicle-reid-0001 -o ~/.cache/vehicle-reid\n"
        "  omz_converter --name vehicle-reid-0001 -d ~/.cache/vehicle-reid\n"
        "或执行项目中的 download_reid_model.sh"
    )


class OpenVINOReIDEmbedder:
    """OpenVINO vehicle-reid-0001 嵌入器"""

    def __init__(self, model_dir: Optional[Union[str, Path]] = None):
        model_dir = _find_openvino_reid_model(model_dir)
        xml_path = model_dir / "vehicle-reid-0001.xml"
        core = Core()
        self.model = core.compile_model(core.read_model(str(xml_path)), "CPU")
        self.out_name = next(iter(self.model.outputs))

    def embed(self, crop: np.ndarray) -> np.ndarray:
        # OpenVINO vehicle-reid-0001 期望 BGR 输入
        inp = _preprocess_reid(crop, rgb=False)
        out = self.model([inp])[self.out_name]
        return _l2_normalize(out).flatten()

    def embed_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(c) for c in crops])


def _get_mps_device() -> str:
    """Apple Silicon 上优先使用 MPS（Metal/CoreML 对应 PyTorch 加速）"""
    if HAS_TORCH and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PyTorchReIDEmbedder:
    """PyTorch ResNet50 嵌入器（备选；Apple Silicon 自动使用 MPS 加速）"""

    def __init__(self, device: Optional[str] = None):
        if not HAS_TORCH:
            raise ImportError("需要安装 torch 和 torchvision")
        dev = device or _get_mps_device()
        self.device = torch.device(dev)
        if "mps" in str(self.device):
            print("Embedding: Apple GPU (MPS)")
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.model.fc = torch.nn.Identity()
        self.model.eval()
        self.model.to(self.device)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def embed(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return np.zeros(2048, dtype=np.float32)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        t = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(t).cpu().numpy().flatten()
        return _l2_normalize(feat)

    def embed_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(c) for c in crops])


def create_embedder(backend: str = "auto", model_dir: Optional[str] = None):
    """
    创建嵌入器

    Args:
        backend: "openvino" | "pytorch" | "pytorch_mps" | "auto"
            pytorch_mps: Apple Silicon 上使用 MPS（Metal/CoreML 对应 PyTorch 加速）
        model_dir: OpenVINO 模型目录（仅 backend=openvino 时有效）
    """
    if backend == "openvino" or (backend == "auto" and HAS_OPENVINO):
        try:
            return OpenVINOReIDEmbedder(model_dir)
        except FileNotFoundError as e:
            if backend == "openvino":
                raise e
            backend = "pytorch"
    if backend == "pytorch_mps":
        return PyTorchReIDEmbedder(device=_get_mps_device())
    if backend == "pytorch" or backend == "auto":
        return PyTorchReIDEmbedder()
    raise ValueError(f"不支持的 backend: {backend}")
