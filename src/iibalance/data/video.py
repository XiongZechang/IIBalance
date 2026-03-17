from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image


def sample_frames_with_fps(video_path: str | Path, target_fps: float = 16.0) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    native_fps = capture.get(cv2.CAP_PROP_FPS)
    if not native_fps or native_fps <= 0.0:
        native_fps = target_fps
    frame_interval = max(native_fps / target_fps, 1.0)
    sampled_frames: list[np.ndarray] = []
    frame_idx = 0
    next_sample = 0.0
    while True:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        if frame_idx + 1e-8 >= next_sample:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            sampled_frames.append(frame_rgb)
            next_sample += frame_interval
        frame_idx += 1
    capture.release()
    if not sampled_frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return sampled_frames


def _largest_face_box(boxes: np.ndarray) -> np.ndarray:
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[int(np.argmax(areas))]


def face_center_crop(
    frame_rgb: np.ndarray, mtcnn: MTCNN, output_size: int = 224
) -> torch.Tensor:
    pil = Image.fromarray(frame_rgb)
    boxes, _ = mtcnn.detect(pil)
    if boxes is None or len(boxes) == 0:
        resized = pil.resize((output_size, output_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    x1, y1, x2, y2 = _largest_face_box(boxes)
    width, height = pil.size
    x1 = int(max(0, np.floor(x1)))
    y1 = int(max(0, np.floor(y1)))
    x2 = int(min(width - 1, np.ceil(x2)))
    y2 = int(min(height - 1, np.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        resized = pil.resize((output_size, output_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    face = pil.crop((x1, y1, x2, y2)).resize((output_size, output_size), Image.BILINEAR)
    arr = np.asarray(face, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def preprocess_video_feature(
    video_path: str | Path,
    output_path: str | Path,
    mtcnn: MTCNN,
    target_fps: float = 16.0,
    output_size: int = 224,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sampled = sample_frames_with_fps(video_path, target_fps=target_fps)
    face_frames = [face_center_crop(frame, mtcnn=mtcnn, output_size=output_size) for frame in sampled]
    video_tensor = torch.stack(face_frames, dim=0)
    torch.save(video_tensor.float(), output_path)
    return output_path
