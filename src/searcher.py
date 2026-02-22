"""
主流程：多车辆编码 + 视频内搜索 + 框选输出
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .detector import VehicleDetector
from .embedding import create_embedder, EMBED_SIZE


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度（向量已 L2 归一化时等价于点积）"""
    return float(np.dot(a, b))


class VehicleSearcher:
    """
    多车辆编码 + 视频搜索
    - 用多张同一车辆图片生成该车辆的 embedding（取平均）
    - 支持同时编码多辆不同的车
    - 在目标视频中检测车辆，与编码库比对，框选匹配车辆
    """

    def __init__(
        self,
        embed_backend: str = "auto",
        embed_model_dir: Optional[str] = None,
        det_conf: float = 0.5,
        match_threshold: float = 0.5,
        det_model_dir: Optional[str] = None,
    ):
        """
        Args:
            embed_backend: "openvino" | "pytorch" | "pytorch_mps" | "auto"
            embed_model_dir: OpenVINO vehicle-reid 模型目录
            det_conf: 车辆检测置信度
            match_threshold: 相似度阈值，高于此认为匹配
            det_model_dir: 检测模型目录
        """
        self.detector = VehicleDetector(conf_thresh=det_conf, model_dir=det_model_dir)
        self.embedder = create_embedder(backend=embed_backend, model_dir=embed_model_dir)
        self.match_threshold = match_threshold
        # 编码库：{ label: embedding }
        self._embeddings: Dict[str, np.ndarray] = {}
        self._colors: Dict[str, Tuple[int, int, int]] = {}

    def add_vehicle(
        self,
        label: str,
        image_paths: Union[List[str], List[Path]],
        color: Optional[Tuple[int, int, int]] = None,
        from_crops: bool = False,
    ) -> None:
        """
        从多张同一车辆图片生成 embedding 并加入编码库

        Args:
            label: 车辆标签，如 "target_car_1"
            image_paths: 该车辆的图片路径列表（多角度更好）
            color: 框选时使用的 BGR 颜色，默认自动分配
            from_crops: 若为 True，图片本身已是车辆裁剪图，不再做检测，整图作为输入
        """
        if not image_paths:
            raise ValueError("image_paths 不能为空")
        crops = []
        for p in image_paths:
            p = Path(p)
            if not p.exists():
                raise FileNotFoundError(str(p))
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError(f"无法读取图片: {p}")
            if from_crops:
                crops.append(img)
            else:
                boxes = self.detector.detect(img)
                for (x1, y1, x2, y2, _) in boxes:
                    crop = self.detector.crop_vehicle(img, (x1, y1, x2, y2))
                    if crop.size > 0:
                        crops.append(crop)
        if not crops:
            raise ValueError(f"在 {image_paths} 中未检测到车辆")
        embs = self.embedder.embed_batch(crops)
        mean_emb = embs.mean(axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
        self._embeddings[label] = mean_emb
        if color is None:
            self._colors[label] = (0, 0, 255)  # BGR 红色
        else:
            self._colors[label] = color

    def search_in_video(
        self,
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        show_all_vehicles: bool = False,
        fps_limit: Optional[float] = None,
        show_progress: bool = True,
        output_frame_idx: Optional[int] = 0,
    ) -> None:
        """
        在视频中搜索已编码车辆，框选匹配项并输出新视频

        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径
            show_all_vehicles: 是否绘制所有检测到的车辆（灰色），匹配的用彩色
            fps_limit: 限制处理帧率，None 表示处理全部
            show_progress: 是否持续显示处理进度百分比
            output_frame_idx: 输出的帧序号（原图无框），None 表示不输出
        """
        if not self._embeddings:
            raise ValueError("请先使用 add_vehicle 添加待搜索车辆")
        video_path = Path(video_path)
        output_path = Path(output_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if output_frame_idx is not None and 0 <= output_frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, output_frame_idx)
            ret, snapshot = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if ret:
                snapshot_path = output_path.parent / (output_path.stem + f"_frame{output_frame_idx}.jpg")
                cv2.imwrite(str(snapshot_path), snapshot)
                print(f"已输出帧 {output_frame_idx}（无框）: {snapshot_path}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        frame_interval = 1
        if fps_limit and fps > fps_limit:
            frame_interval = max(1, int(fps / fps_limit))
        labels = list(self._embeddings.keys())
        emb_matrix = np.stack([self._embeddings[k] for k in labels])
        frame_idx = 0
        records: List[Tuple[int, str, int, int, int, int, float]] = []  # frame, label, x1, y1, x2, y2, sim
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval != 0:
                frame_idx += 1
                out.write(frame)
                if show_progress and total > 0:
                    pct = min(100.0, frame_idx / total * 100)
                    print(f"\r处理进度: {pct:.1f}% ({frame_idx}/{total})", end="", flush=True)
                continue
            boxes = self.detector.detect(frame)
            for (x1, y1, x2, y2, conf) in boxes:
                crop = self.detector.crop_vehicle(frame, (x1, y1, x2, y2))
                emb = self.embedder.embed(crop)
                sim = np.dot(emb_matrix, emb)
                best_idx = np.argmax(sim)
                best_sim = sim[best_idx]
                if best_sim >= self.match_threshold:
                    label = labels[best_idx]
                    records.append((frame_idx, label, x1, y1, x2, y2, float(best_sim)))
                    color = self._colors[label]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 8)
                    cv2.putText(
                        frame, f"{label} {best_sim:.2f}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 2.4, color, 3
                    )
                elif show_all_vehicles:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 4)
            frame_idx += 1
            out.write(frame)
            if show_progress and total > 0:
                pct = min(100.0, frame_idx / total * 100)
                print(f"\r处理进度: {pct:.1f}% ({frame_idx}/{total})", end="", flush=True)
        if show_progress and total > 0:
            print()  # 换行
        cap.release()
        out.release()

        txt_path = output_path.with_suffix(".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("# frame, label, x1, y1, x2, y2, similarity\n")
            for fr, lb, x1, y1, x2, y2, s in records:
                f.write(f"frame={fr} label={lb} box={x1},{y1},{x2},{y2} sim={s:.4f}\n")
        print(f"已输出检测记录: {txt_path}")

    def search_in_image(
        self,
        image_path: Union[str, Path],
        output_path: Union[str, Path],
        show_all_vehicles: bool = False,
    ) -> np.ndarray:
        """
        在图片中搜索已编码车辆，框选匹配项并保存

        Args:
            image_path: 输入图片路径
            output_path: 输出图片路径
            show_all_vehicles: 是否绘制所有检测到的车辆（灰色），匹配的用彩色

        Returns:
            带框选的图像（numpy 数组）
        """
        if not self._embeddings:
            raise ValueError("请先使用 add_vehicle 添加待搜索车辆")
        image_path = Path(image_path)
        output_path = Path(output_path)
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"无法读取图片: {image_path}")
        labels = list(self._embeddings.keys())
        emb_matrix = np.stack([self._embeddings[k] for k in labels])
        boxes = self.detector.detect(frame)
        for (x1, y1, x2, y2, conf) in boxes:
            crop = self.detector.crop_vehicle(frame, (x1, y1, x2, y2))
            emb = self.embedder.embed(crop)
            sim = np.dot(emb_matrix, emb)
            best_idx = np.argmax(sim)
            best_sim = sim[best_idx]
            if best_sim >= self.match_threshold:
                label = labels[best_idx]
                color = self._colors[label]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 8)
                cv2.putText(
                    frame, f"{label} {best_sim:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 2.4, color, 3
                )
            elif show_all_vehicles:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 4)
        cv2.imwrite(str(output_path), frame)
        return frame
