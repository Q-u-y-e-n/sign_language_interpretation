"""
Tiện ích dùng chung: đường dẫn, mở camera, MediaPipe, vẽ chữ tiếng Việt, đọc cấu hình.
"""
import os
import json
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing

STATIC_CSV_PATH = "data/processed/vietnamese_alphabet_landmarks.csv"
DYNAMIC_DIR = "data/processed/dynamic_data"
RAW_VIDEO_DIR = "data/raw/dynamic_videos"
SAVED_DIR = "saved_models"
STATIC_MODEL_PATH = os.path.join(SAVED_DIR, "static_model.pkl")
DYNAMIC_MODEL_PATH = os.path.join(SAVED_DIR, "dynamic_model.pkl")
DYNAMIC_SCALER_PATH = os.path.join(SAVED_DIR, "dynamic_scaler.pkl")
LABELS_CONFIG_PATH = "labels_config.json"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_labels_config(path=LABELS_CONFIG_PATH):
    if not os.path.exists(path):
        print(f"[Cảnh báo] Không thấy {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def open_camera(width=640, height=480):
    for idx in (0, 1):
        for backend in (cv2.CAP_DSHOW, None):
            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                for _ in range(20):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
                    time.sleep(0.05)
            cap.release()
    return None


def create_hands():
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.5,
    )


_FONT_CANDIDATES = [
    "arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
_font_warned = False


@lru_cache(maxsize=16)
def get_font(size):
    global _font_warned
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    if not _font_warned:
        print("[Cảnh báo] Không tìm thấy font hỗ trợ tiếng Việt.")
        _font_warned = True
    return ImageFont.load_default()


def draw_texts(img, items):
    if not items:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, pos, color, size in items:
        draw.text(pos, text, font=get_font(size), fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _dist(lm, a, b):
    return float(np.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y))


def is_x_gesture(landmarks):
    """
    Kiểm tra cử chỉ chữ X thực sự:
    - Ngón trỏ co gập hình móc câu: đầu ngón trỏ (8) co thấp gần hoặc ngang khớp giữa (6).
    - Các ngón giữa (12), áp út (16), út (20) đều gập sâu vào lòng bàn tay.
    """
    hand_size = _dist(landmarks, 0, 9)
    if hand_size < 1e-4:
        hand_size = 1.0

    index_curled = (_dist(landmarks, 5, 8) / hand_size < 0.48) and (landmarks[8].y >= landmarks[6].y - 0.03)
    middle_folded = landmarks[12].y > landmarks[10].y
    ring_folded = landmarks[16].y > landmarks[14].y
    pinky_folded = landmarks[20].y > landmarks[18].y
    return index_curled and middle_folded and ring_folded and pinky_folded


def refine_static_label(landmarks, label):
    """
    Bộ lọc phân định hình học chuẩn xác theo QIPEDC 2020:
    1. I vs Y: Ngón cái khép (I) hay xòe mở rộng (Y).
    2. H vs U vs V: 2 ngón chĩa ngang (H), 2 ngón dựng đứng khép sát (U), 2 ngón dựng đứng xòe rộng (V).
    3. D vs DD (Đ): Ngón cái vắt chéo/cắt ngang thân ngón trỏ (DD) hay ngón cái chạm ngón giữa (D).
    4. D vs X: Ngón trỏ thẳng đứng (D) hay ngón trỏ co móc câu (X).
    5. B vs SPACE: Ngón cái khép sát (B) hay mở rộng (SPACE).
    6. M vs N: 3 ngón chúc xuống (M) hay 2 ngón chúc xuống (N).
    7. C vs O: Vòm mở rộng (C) hay khép chụm kín (O).
    """
    hand_size = _dist(landmarks, 0, 9)
    if hand_size < 1e-4:
        hand_size = 1.0

    # 1. Phân định I vs Y
    if label in ('I', 'Y'):
        thumb_spread = _dist(landmarks, 4, 5) / hand_size
        return 'Y' if thumb_spread > 0.35 else 'I'

    # 2. Phân định H vs U vs V
    # Đo vector hướng của ngón trỏ (khớp gốc 5 -> đầu ngón 8)
    dx_index = abs(landmarks[8].x - landmarks[5].x)
    dy_index = abs(landmarks[8].y - landmarks[5].y)

    if label in ('H', 'U', 'V'):
        # Nếu ngón chĩa ngang rõ rệt (|dx| >= |dy|) -> Chắc chắn là chữ H
        if dx_index >= dy_index * 0.90:
            return 'H'
        # Nếu ngón dựng đứng hướng lên trên (dy > dx)
        else:
            dist_uv = _dist(landmarks, 8, 12) / hand_size
            return 'V' if dist_uv > 0.28 else 'U'

    # 3. Phân định D vs X
    if label in ('D', 'X'):
        if is_x_gesture(landmarks):
            return 'X'
        index_straight = (landmarks[8].y < landmarks[6].y) and (_dist(landmarks, 5, 8) / hand_size > 0.50)
        if index_straight:
            # Nếu ngón trỏ thẳng đứng, kiểm tra tiếp xem là D hay DD
            dist_cross = _dist(landmarks, 4, 6) / hand_size
            thumb_cross_x = abs(landmarks[4].x - landmarks[6].x)
            if dist_cross < 0.18 or thumb_cross_x < 0.05:
                return 'DD'
            return 'D'

    # 4. Phân biệt D vs DD (Đ)
    if label in ('D', 'DD'):
        dist_cross = _dist(landmarks, 4, 6) / hand_size
        thumb_cross_x = abs(landmarks[4].x - landmarks[6].x)
        # Chữ Đ: ngón cái duỗi ngang hoặc vắt chéo cắt qua ngón trỏ
        if dist_cross < 0.18 or thumb_cross_x < 0.05:
            return 'DD'
        return 'D'

    # 5. Phân biệt B vs SPACE
    if label in ('B', 'SPACE'):
        dist_thumb_to_index = _dist(landmarks, 4, 5) / hand_size
        return 'SPACE' if dist_thumb_to_index > 0.38 else 'B'

    # 6. Phân biệt M vs N
    if label in ('M', 'N'):
        ring_extension = landmarks[16].y - landmarks[14].y
        ring_middle_diff = abs(landmarks[16].y - landmarks[12].y) / hand_size
        if ring_middle_diff < 0.18 and ring_extension > 0.02:
            return 'M'
        return 'N'

    # 7. Phân biệt C vs O
    if label in ('C', 'O'):
        dist_c_o = min(_dist(landmarks, 4, 8), _dist(landmarks, 4, 12)) / hand_size
        return 'C' if dist_c_o > 0.27 else 'O'

    return label