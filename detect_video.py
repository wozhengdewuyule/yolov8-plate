import argparse
from collections import Counter, deque
import ctypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from plate_recognition.double_plate_split_merge import get_split_merge
from plate_recognition.plate_rec import get_plate_result, init_model
from ultralytics.nn.tasks import attempt_load_weights


PLATE_COLOR_BGR = {
    "蓝色": (220, 120, 20),
    "绿色": (60, 190, 60),
    "黄色": (0, 200, 240),
    "白色": (230, 230, 230),
    "黑色": (60, 60, 60),
}


def select_device(device_arg: str = "auto") -> torch.device:
    """自动或手动选择最佳推理设备（CUDA -> Intel XPU -> CPU）。"""
    req = device_arg.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到可用的 NVIDIA CUDA GPU，请改用 --device auto 或 --device cpu")
        return torch.device("cuda")
    if req == "xpu":
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise RuntimeError("未检测到可用的 Intel XPU GPU，请改用 --device auto 或 --device cpu")
        return torch.device("xpu")
    return torch.device(req)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def letter_box(img: np.ndarray, size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    r = min(size[0] / h, size[1] / w)
    new_h, new_w = int(h * r), int(w * r)
    new_img = cv2.resize(img, (new_w, new_h))
    left = int((size[1] - new_w) / 2)
    top = int((size[0] - new_h) / 2)
    right = size[1] - left - new_w
    bottom = size[0] - top - new_h
    padded = cv2.copyMakeBorder(
        new_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, r, left, top


def xywh2xyxy(det: torch.Tensor) -> torch.Tensor:
    y = det.clone()
    y[:, 0] = det[:, 0] - det[:, 2] / 2
    y[:, 1] = det[:, 1] - det[:, 3] / 2
    y[:, 2] = det[:, 0] + det[:, 2] / 2
    y[:, 3] = det[:, 1] + det[:, 3] / 2
    return y


def nms_boxes(dets: torch.Tensor, iou_thresh: float) -> List[int]:
    y_box_score = dets[:, :5]
    index = torch.argsort(y_box_score[:, -1], descending=True)
    zero_ = torch.tensor(0.0, device=dets.device, dtype=dets.dtype)
    keep: List[int] = []
    while index.numel() > 0:
        i = index[0].item()
        keep.append(i)
        if index.numel() == 1:
            break
        rest = index[1:]
        x1 = torch.maximum(y_box_score[i, 0], y_box_score[rest, 0])
        y1 = torch.maximum(y_box_score[i, 1], y_box_score[rest, 1])
        x2 = torch.minimum(y_box_score[i, 2], y_box_score[rest, 2])
        y2 = torch.minimum(y_box_score[i, 3], y_box_score[rest, 3])
        w = torch.maximum(zero_, x2 - x1)
        h = torch.maximum(zero_, y2 - y1)
        inter_area = w * h
        area1 = (y_box_score[i, 2] - y_box_score[i, 0]) * (y_box_score[i, 3] - y_box_score[i, 1])
        area2 = (y_box_score[rest, 2] - y_box_score[rest, 0]) * (y_box_score[rest, 3] - y_box_score[rest, 1])
        iou = inter_area / (area1 + area2 - inter_area + 1e-6)
        idx = torch.where(iou <= iou_thresh)[0]
        index = rest[idx]
    return keep


def restore_box(dets: torch.Tensor, r: float, left: int, top: int) -> torch.Tensor:
    dets[:, [0, 2]] -= left
    dets[:, [1, 3]] -= top
    dets[:, :4] /= r
    return dets


def pre_processing(
    img: np.ndarray, img_size: int, device: torch.device
) -> Tuple[torch.Tensor, float, int, int]:
    padded, r, left, top = letter_box(img, (img_size, img_size))
    tensor_img = padded[:, :, ::-1].transpose((2, 0, 1)).copy()
    tensor = torch.from_numpy(tensor_img).to(device, non_blocking=True).float() / 255.0
    return tensor.unsqueeze(0), r, left, top


def post_processing(
    prediction: torch.Tensor, conf: float, iou_thresh: float, r: float, left: int, top: int
) -> List[List[float]]:
    prediction = prediction.detach().cpu().permute(0, 2, 1).squeeze(0).contiguous()
    xc = prediction[:, 4:6].amax(1) > conf
    x = prediction[xc]
    if x.shape[0] == 0:
        return []
    boxes = xywh2xyxy(x[:, :4])
    score, cls_idx = torch.max(x[:, 4:6], dim=-1, keepdim=True)
    x = torch.cat((boxes, score, x[:, 6:14], cls_idx.to(x.dtype)), dim=1)
    keep = nms_boxes(x, iou_thresh)
    x = restore_box(x[keep], r, left, top)
    return x.numpy().tolist()


def detect_and_recognize_frame(
    frame: np.ndarray,
    detect_model: torch.nn.Module,
    plate_rec_model: torch.nn.Module,
    device: torch.device,
    img_size: int = 640,
    conf_thresh: float = 0.3,
    iou_thresh: float = 0.5,
) -> List[Dict]:
    h, w = frame.shape[:2]
    results: List[Dict] = []

    with torch.inference_mode():
        inp, r, left, top = pre_processing(frame, img_size, device)
        predict = detect_model(inp)[0]
        outputs = post_processing(predict, conf_thresh, iou_thresh, r, left, top)

        for out in outputs:
            x1 = max(0, min(w - 1, int(out[0])))
            y1 = max(0, min(h - 1, int(out[1])))
            x2 = max(0, min(w, int(out[2])))
            y2 = max(0, min(h, int(out[3])))
            if x2 - x1 < 8 or y2 - y1 < 6:
                continue

            plate_type = int(out[-1])
            roi_img = frame[y1:y2, x1:x2]
            if plate_type == 1:
                roi_img = get_split_merge(roi_img)
                if roi_img is None or roi_img.size == 0:
                    continue

            plate_no, rec_prob, plate_color, color_conf = get_plate_result(
                roi_img, device, plate_rec_model, is_color=True
            )
            results.append(
                {
                    "rect": [x1, y1, x2, y2],
                    "plate_no": plate_no,
                    "plate_color": plate_color,
                    "plate_type": plate_type,
                    "detect_conf": float(out[4]),
                    "rec_conf": float(np.mean(rec_prob)) if len(rec_prob) else 0.0,
                    "color_conf": float(color_conf),
                }
            )
    return results


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def normalized_center_distance(box_a: List[int], box_b: List[int]) -> float:
    cx_a = (box_a[0] + box_a[2]) * 0.5
    cy_a = (box_a[1] + box_a[3]) * 0.5
    cx_b = (box_b[0] + box_b[2]) * 0.5
    cy_b = (box_b[1] + box_b[3]) * 0.5
    diag = max(
        1.0,
        np.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1]),
        np.hypot(box_b[2] - box_b[0], box_b[3] - box_b[1]),
    )
    return float(np.hypot(cx_a - cx_b, cy_a - cy_b) / diag)


@dataclass
class PlateTrack:
    track_id: int
    rect: List[int]
    window_size: int
    history: deque = field(default_factory=deque)
    missed: int = 0
    confirmed: bool = False
    confirmed_plate: Optional[Tuple[str, str, int]] = None
    vote_count: int = 0
    reported: bool = False

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.window_size)


class PlateStabilityTracker:
    """多帧稳定性投票过滤器：避免移动/模糊导致的单帧误识。"""

    def __init__(
        self,
        confirm_frames: int = 4,
        vote_window: int = 7,
        max_missed: int = 15,
        iou_threshold: float = 0.25,
        max_center_dist: float = 1.2,
    ) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.vote_window = max(self.confirm_frames, vote_window)
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.max_center_dist = max_center_dist
        self._next_id = 1
        self._tracks: Dict[int, PlateTrack] = {}

    def _match_track(self, rect: List[int], used_ids: set) -> Optional[int]:
        best_id = None
        best_score = -1.0
        for tid, track in self._tracks.items():
            if tid in used_ids:
                continue
            iou = compute_iou(rect, track.rect)
            dist = normalized_center_distance(rect, track.rect)
            if iou >= self.iou_threshold or dist <= self.max_center_dist:
                score = iou * 2.0 - dist * 0.5
                if score > best_score:
                    best_score = score
                    best_id = tid
        return best_id

    def update(self, detections: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """更新当前帧检测结果，返回 (带稳定状态的结果列表, 本帧新确认的车牌列表)。"""
        used_ids = set()
        output_results: List[Dict] = []
        newly_confirmed: List[Dict] = []

        for det in detections:
            rect = det["rect"]
            tid = self._match_track(rect, used_ids)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = PlateTrack(
                    track_id=tid, rect=rect, window_size=self.vote_window
                )
            track = self._tracks[tid]
            used_ids.add(tid)
            track.rect = rect
            track.missed = 0

            plate_no = det["plate_no"].strip()
            candidate = (plate_no, det["plate_color"], det["plate_type"])
            # 过滤明显过短的残缺识别（中国车牌通常 7~8 位，放宽至 >=6 以兼容特殊牌）
            if len(plate_no) >= 6:
                track.history.append(candidate)

            if track.history:
                best_candidate, votes = Counter(track.history).most_common(1)[0]
                track.vote_count = votes
                if votes >= self.confirm_frames:
                    if track.confirmed_plate != best_candidate:
                        track.confirmed = True
                        track.confirmed_plate = best_candidate
                        track.reported = False
            else:
                track.vote_count = 0

            item = dict(det)
            item["track_id"] = tid
            item["confirmed"] = track.confirmed
            item["vote_count"] = track.vote_count
            item["confirm_target"] = self.confirm_frames

            if track.confirmed and track.confirmed_plate is not None:
                item["plate_no"] = track.confirmed_plate[0]
                item["plate_color"] = track.confirmed_plate[1]
                item["plate_type"] = track.confirmed_plate[2]
                if not track.reported:
                    track.reported = True
                    newly_confirmed.append(item)

            output_results.append(item)

        stale_ids = []
        for tid, track in self._tracks.items():
            if tid not in used_ids:
                track.missed += 1
                if track.missed > self.max_missed:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        return output_results, newly_confirmed


class ChineseTextRenderer:
    """缓存中文字体并每帧仅做一次 PIL 转换，避免反复加载 .ttf 拖慢帧率。"""

    def __init__(self, font_path: str = "fonts/platech.ttf", font_size: int = 24) -> None:
        resolved = Path(font_path)
        if not resolved.is_absolute():
            resolved = Path(__file__).resolve().parent / resolved
        if resolved.exists():
            self.font = ImageFont.truetype(str(resolved), font_size, encoding="utf-8")
        else:
            self.font = ImageFont.load_default()
        self.font_size = font_size

    def measure(self, text: str) -> Tuple[int, int]:
        bbox = self.font.getbbox(text)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def draw_labels(
        self, frame: np.ndarray, labels: List[Tuple[str, int, int, Tuple[int, int, int]]]
    ) -> np.ndarray:
        if not labels:
            return frame
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        for text, x, y, rgb_color in labels:
            draw.text((x, y), text, fill=rgb_color, font=self.font)
        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def draw_frame_overlays(
    frame: np.ndarray,
    results: List[Dict],
    renderer: ChineseTextRenderer,
    fps: float,
    device_label: str,
    recent_confirmed: deque,
    show_unconfirmed: bool = True,
) -> np.ndarray:
    """在原始高清帧上直接绘制车牌框、识别结果和 FPS 信息，不对原帧做缩小。"""
    h, w = frame.shape[:2]
    base_thickness = max(2, int(round(h / 360.0)))
    text_tasks: List[Tuple[str, int, int, Tuple[int, int, int]]] = []

    for res in results:
        confirmed = res["confirmed"]
        if not confirmed and not show_unconfirmed:
            continue

        x1, y1, x2, y2 = res["rect"]
        plate_color = res["plate_color"]
        plate_type_str = "双层" if res["plate_type"] == 1 else ""

        if confirmed:
            box_bgr = PLATE_COLOR_BGR.get(plate_color, (0, 220, 0))
            label = f"{res['plate_no']} {plate_color}{plate_type_str}"
            bg_bgr = box_bgr
            text_rgb = (0, 0, 0) if plate_color in ("黄色", "白色") else (255, 255, 255)
            thickness = base_thickness + 1
        else:
            box_bgr = (0, 165, 255)  # 橙色表示仍在多帧稳定确认中
            raw_no = res["plate_no"] or "..."
            label = f"{raw_no} ({res['vote_count']}/{res['confirm_target']})"
            bg_bgr = (40, 40, 40)
            text_rgb = (255, 200, 80)
            thickness = base_thickness

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_bgr, thickness, cv2.LINE_AA)

        tw, th = renderer.measure(label)
        pad_x, pad_y = 8, 5
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        tx = max(0, min(w - box_w, x1))
        ty = y1 - box_h - 2
        if ty < 0:
            ty = min(h - box_h, y2 + 2)

        cv2.rectangle(frame, (tx, ty), (tx + box_w, ty + box_h), bg_bgr, cv2.FILLED)
        text_tasks.append((label, tx + pad_x, ty + pad_y - 2, text_rgb))

    # 左上角 HUD：FPS + 设备 + 原画分辨率 + 最近确认车牌
    hud_lines = [f"FPS: {fps:5.1f} | {device_label} | {w}x{h}"]
    if recent_confirmed:
        hud_lines.append("已确认: " + "  ".join(list(recent_confirmed)[-3:]))

    hud_w = max(renderer.measure(line)[0] for line in hud_lines) + 24
    hud_h = len(hud_lines) * (renderer.font_size + 8) + 14
    hx1, hy1 = 10, 10
    hx2, hy2 = min(w, hx1 + hud_w), min(h, hy1 + hud_h)
    if hx2 > hx1 and hy2 > hy1:
        roi = frame[hy1:hy2, hx1:hx2]
        bg = np.full_like(roi, (20, 20, 20))
        cv2.addWeighted(bg, 0.65, roi, 0.35, 0, roi)

    for idx, line in enumerate(hud_lines):
        color = (0, 255, 120) if idx == 0 else (255, 255, 255)
        text_tasks.append((line, 22, 16 + idx * (renderer.font_size + 8), color))

    return renderer.draw_labels(frame, text_tasks)


def enable_windows_dpi_awareness() -> None:
    """开启 Windows Per-Monitor DPI 感知，避免系统高分屏缩放导致 OpenCV 窗口被裁切或模糊。"""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def get_screen_size() -> Tuple[int, int]:
    """获取当前主屏幕物理分辨率（宽, 高）。"""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            sw = int(user32.GetSystemMetrics(0))
            sh = int(user32.GetSystemMetrics(1))
            if sw > 0 and sh > 0:
                return sw, sh
        except Exception:
            pass
    return 1920, 1080


def compute_fit_window_geometry(
    frame_w: int, frame_h: int, screen_w: int, screen_h: int, margin_ratio: float = 0.86
) -> Tuple[int, int, int, int]:
    """计算等比自适应屏幕且居中显示的窗口尺寸与位置，保证完整显示不越界。"""
    max_w = max(320, int(screen_w * margin_ratio))
    max_h = max(240, int(screen_h * margin_ratio))
    scale = min(1.0, max_w / max(1, frame_w), max_h / max(1, frame_h))
    win_w = max(320, int(round(frame_w * scale)))
    win_h = max(240, int(round(frame_h * scale)))
    pos_x = max(0, (screen_w - win_w) // 2)
    pos_y = max(0, (screen_h - win_h) // 2)
    return win_w, win_h, pos_x, pos_y


def setup_display_window(
    window_name: str,
    frame_w: int,
    frame_h: int,
    fullscreen: bool,
) -> Tuple[int, int, int, int]:
    """创建可自由缩放的预览窗口，按原比例自适应屏幕并设置初始窗口/全屏状态。"""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    screen_w, screen_h = get_screen_size()
    win_geom = compute_fit_window_geometry(frame_w, frame_h, screen_w, screen_h)
    apply_window_mode(window_name, fullscreen, win_geom)
    return win_geom


def apply_window_mode(
    window_name: str, fullscreen: bool, win_geom: Tuple[int, int, int, int]
) -> None:
    """在全屏模式与自适应窗口模式之间切换。"""
    if fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        win_w, win_h, pos_x, pos_y = win_geom
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, win_w, win_h)
        cv2.moveWindow(window_name, pos_x, pos_y)


def open_video_source(
    source: str, cam_width: int = 1280, cam_height: int = 720
) -> Tuple[cv2.VideoCapture, bool]:
    """打开本地视频文件、RTSP 流或本机摄像头（数字索引如 0）。"""
    if source.isdigit():
        cam_idx = int(source)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            # 避免 OpenCV 在 Windows 上默认以 640x480 模糊分辨率打开摄像头
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if cam_width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
            if cam_height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)
        return cap, True
    cap = cv2.VideoCapture(source)
    return cap, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 实时摄像头/视频流车牌识别（含多帧投票防抖）")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="视频源：摄像头索引（如 0）或本地视频路径 / RTSP 地址",
    )
    parser.add_argument(
        "--detect_model",
        type=str,
        default="weights/yolov8s.pt",
        help="YOLOv8 车牌检测权重路径",
    )
    parser.add_argument(
        "--rec_model",
        type=str,
        default="weights/plate_rec_color.pth",
        help="车牌字符与颜色识别权重路径",
    )
    parser.add_argument("--img_size", type=int, default=640, help="检测网络输入分辨率")
    parser.add_argument("--conf", type=float, default=0.35, help="车牌检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU 阈值")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="推理设备：auto / cuda / xpu / cpu",
    )
    parser.add_argument(
        "--confirm_frames",
        type=int,
        default=4,
        help="多帧稳定性投票阈值：窗口内至少一致的帧数（默认 4 帧）",
    )
    parser.add_argument(
        "--vote_window",
        type=int,
        default=7,
        help="滑动投票窗口大小（默认最近 7 帧）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="可选：保存标注后的输出视频路径（如 result/out.mp4）",
    )
    parser.add_argument(
        "--hide_unconfirmed",
        action="store_true",
        help="仅显示已通过多帧投票确认的车牌，隐藏识别中的候选框",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="启动时直接全屏显示预览窗口（播放中也可随时按 f 键切换）",
    )
    parser.add_argument(
        "--cam_width",
        type=int,
        default=1280,
        help="摄像头请求采集宽度（仅对摄像头输入生效，默认 1280，设为 0 使用驱动默认）",
    )
    parser.add_argument(
        "--cam_height",
        type=int,
        default=720,
        help="摄像头请求采集高度（仅对摄像头输入生效，默认 720，设为 0 使用驱动默认）",
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="无窗口模式（用于后台批量处理视频或自动化测试）",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="最多处理帧数（0 表示不限制，常用于快速测试）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_show:
        enable_windows_dpi_awareness()

    device = select_device(args.device)
    device_label = device.type.upper()
    if device.type == "cuda":
        device_label = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        device_label = f"XPU ({torch.xpu.get_device_name(0)})"

    print(f"[INFO] 使用推理设备: {device_label}")
    detect_model = attempt_load_weights(args.detect_model, device=device)
    detect_model.eval()
    plate_rec_model = init_model(device, args.rec_model, is_color=True)

    # 预热检测与识别两个模型，避免首帧编译/内核初始化拉低 FPS 统计
    with torch.inference_mode():
        dummy_det = torch.zeros((1, 3, args.img_size, args.img_size), device=device)
        _ = detect_model(dummy_det)
        dummy_rec = torch.zeros((1, 3, 48, 168), device=device)
        _ = plate_rec_model(dummy_rec)
    sync_device(device)

    cap, is_camera = open_video_source(
        args.source, cam_width=args.cam_width, cam_height=args.cam_height
    )
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {args.source}")

    writer = None
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0

    tracker = PlateStabilityTracker(
        confirm_frames=args.confirm_frames,
        vote_window=args.vote_window,
    )
    renderer: Optional[ChineseTextRenderer] = None
    recent_confirmed: deque = deque(maxlen=10)

    print(
        f"[INFO] 开始视频流推理 (source={args.source}, confirm_frames={args.confirm_frames}/{args.vote_window})。"
        + ("按 'f' 切换全屏/窗口，按 'q' 或 'ESC' 退出。" if not args.no_show else "")
    )

    frame_count = 0
    ema_fps = 0.0
    total_infer_time = 0.0
    window_name = "YOLOv8 License Plate Recognition (F: Fullscreen | Q/ESC: Quit)"
    window_initialized = False
    is_fullscreen = bool(args.fullscreen)
    win_geom: Tuple[int, int, int, int] = (1280, 720, 100, 100)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_camera:
                    print("[WARN] 摄像头读取帧失败，正在退出...")
                break

            frame_h, frame_w = frame.shape[:2]
            if renderer is None:
                font_size = max(22, min(48, int(round(frame_h * 0.028))))
                renderer = ChineseTextRenderer(font_path="fonts/platech.ttf", font_size=font_size)
                print(f"[INFO] 视频源原始分辨率: {frame_w}x{frame_h}（原画质渲染，不缩小预览/导出帧）")

            if args.output and writer is None:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (frame_w, frame_h))
                print(f"[INFO] 标注视频将按原画质 {frame_w}x{frame_h} 保存至: {out_path}")

            if not args.no_show and not window_initialized:
                win_geom = setup_display_window(window_name, frame_w, frame_h, is_fullscreen)
                window_initialized = True

            t0 = time.perf_counter()
            # 推理内部仅对临时副本做 letter_box 缩放，原高清帧 frame 保持原分辨率不变
            detections = detect_and_recognize_frame(
                frame=frame,
                detect_model=detect_model,
                plate_rec_model=plate_rec_model,
                device=device,
                img_size=args.img_size,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
            )
            sync_device(device)
            dt = max(1e-6, time.perf_counter() - t0)
            total_infer_time += dt
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            tracked_results, newly_confirmed = tracker.update(detections)
            frame_count += 1

            for item in newly_confirmed:
                plate_type_str = "双层" if item["plate_type"] == 1 else ""
                tag = f"{item['plate_no']}({item['plate_color']}{plate_type_str})"
                recent_confirmed.append(tag)
                print(
                    f"[CONFIRMED] Frame #{frame_count:04d} | Track #{item['track_id']} | "
                    f"车牌: {item['plate_no']} | 颜色: {item['plate_color']}{plate_type_str} | "
                    f"投票: {item['vote_count']}/{args.vote_window} | 检测置信度: {item['detect_conf']:.2f}"
                )

            vis_frame = draw_frame_overlays(
                frame=frame,
                results=tracked_results,
                renderer=renderer,
                fps=ema_fps,
                device_label=device.type.upper(),
                recent_confirmed=recent_confirmed,
                show_unconfirmed=not args.hide_unconfirmed,
            )

            if writer is not None:
                writer.write(vis_frame)

            if not args.no_show:
                cv2.imshow(window_name, vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("f"), ord("F")):
                    is_fullscreen = not is_fullscreen
                    apply_window_mode(window_name, is_fullscreen, win_geom)
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    if frame_count > 0:
        avg_fps = frame_count / max(1e-6, total_infer_time)
        print(
            f"[INFO] 推理结束：共处理 {frame_count} 帧，平均推理帧率 {avg_fps:.1f} FPS"
            f"（单帧平均 {1000.0 / avg_fps:.1f} ms）。"
        )


if __name__ == "__main__":
    main()
