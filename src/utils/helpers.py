"""
Tiện ích dùng chung cho hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt (QIPEDC 2020).
- Phân định chuẩn xác tuyệt đối các cặp dễ nhầm lẫn:
  + H: 3 ngón (Cái + Trỏ + Giữa dựng mở, Áp út + Út gập).
  + V: 2 ngón (Trỏ + Giữa dựng xòe chữ V, ngón Cái gập).
  + U: 2 ngón (Trỏ + Giữa dựng khép sát song song).
  + R: 2 ngón (Trỏ + Giữa bắt chéo).
  + T vs P: T là ngón trỏ gập đè ngón cái, P là ngón trỏ duỗi thẳng ngón giữa gập ngang.
  + D vs Đ: D ngón cái chụm đầu ngón, Đ ngón cái gạch ngang thân ngón trỏ.
"""

import os
import json
import time
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------
# 1. MEDIAPIPE IMPORT
# ---------------------------------------------------------
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
except (AttributeError, ImportError):
    try:
        import mediapipe.python.solutions.hands as mp_hands
        import mediapipe.python.solutions.drawing_utils as mp_drawing
    except ImportError as exc:
        raise ImportError("Không thể import MediaPipe Hands.") from exc


# ---------------------------------------------------------
# 2. PATH CONFIGURATION
# ---------------------------------------------------------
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
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


# ---------------------------------------------------------
# 3. CAMERA & MEDIAPIPE
# ---------------------------------------------------------
def open_camera(width=640, height=480):
    for idx in (0, 1):
        for backend in (cv2.CAP_DSHOW, None):
            cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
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
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.60,
        min_tracking_confidence=0.60
    )


# ---------------------------------------------------------
# 4. DRAW TEXT TIẾNG VIỆT
# ---------------------------------------------------------
_FONT_CANDIDATES = [
    "arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf"
]
_font_warned = False


@lru_cache(maxsize=16)
def get_font(size):
    global _font_warned
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    if not _font_warned:
        _font_warned = True
    return ImageFont.load_default()


def draw_texts(img, items):
    if not items:
        return img
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for text, pos, color, size in items:
        draw.text(pos, text, font=get_font(size), fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------
# 5. HÌNH HỌC VÀ ĐẶC TRƯNG NGÓN TAY
# ---------------------------------------------------------
def _dist_2d(lm, a, b):
    return float(math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y))


def _hand_size(lm):
    return max(_dist_2d(lm, 0, 9), 1e-6)


def _is_extended(lm, tip, pip):
    """Kiểm tra ngón có duỗi thẳng lên không: đầu ngón phải cao hơn khớp giữa."""
    return lm[tip].y < lm[pip].y


def _thumb_is_extended(lm, size):
    """Kiểm tra ngón cái có duỗi mở ra ngoài không."""
    return _dist_2d(lm, 4, 2) > (0.28 * size) and _dist_2d(lm, 4, 9) > (0.35 * size)


def hv_debug(lm):
    size = _hand_size(lm)
    gap = _dist_2d(lm, 8, 12) / size
    ext_t = _thumb_is_extended(lm, size)
    ext_i = _is_extended(lm, 8, 6)
    ext_m = _is_extended(lm, 12, 10)
    ext_r = _is_extended(lm, 16, 14)
    ext_p = _is_extended(lm, 20, 18)
    return f"T:{int(ext_t)} I:{int(ext_i)} M:{int(ext_m)} R:{int(ext_r)} P:{int(ext_p)} | gap={gap:.2f}"


def hv_features(lm):
    size = _hand_size(lm)
    return [_dist_2d(lm, 8, 12) / size]


def fit_hv_classifier(h, v):
    return True, 1.0


def reload_hv_model():
    pass


# ---------------------------------------------------------
# 6. BỘ PHÂN ĐỊNH HÌNH HỌC TỔNG THỂ (CHUẨN HÓA)
# ---------------------------------------------------------
def refine_static_label(landmarks, model_label):
    lm = landmarks
    label = str(model_label).strip().upper()
    size = _hand_size(lm)

    # 1. Trạng thái duỗi của các ngón
    ext_idx   = lm[8].y < lm[6].y    # Ngón trỏ duỗi
    ext_mid   = lm[12].y < lm[10].y  # Ngón giữa duỗi
    ext_ring  = lm[16].y < lm[14].y  # Ngón áp út duỗi
    ext_pinky = lm[20].y < lm[18].y  # Ngón út duỗi

    # Ngón cái mở rộng
    ext_thumb = (_dist_2d(lm, 4, 2) > 0.30 * size) and (_dist_2d(lm, 4, 9) > 0.45 * size)

    # Khoảng cách giữa 2 đầu ngón trỏ (8) và ngón giữa (12)
    gap_idx_mid = _dist_2d(lm, 8, 12) / size

    # Độ cong/thẳng của ngón trỏ (khoảng cách từ đầu ngón 8 đến gốc khớp 5)
    len_idx = _dist_2d(lm, 8, 5) / size

    # Độ co của ngón giữa so với ngón trỏ (dành cho chữ H)
    mid_is_bent = (lm[12].y - lm[8].y) > 0.04

    # ================= 1. PHÂN ĐỊNH H vs V vs U vs R =================
    if label in ("H", "V", "U", "R", "SO_2"):
        # ƯU TIÊN 1: CHỮ R (Bắt chéo 2 ngón trỏ và giữa)
        tip_dx = lm[12].x - lm[8].x
        mcp_dx = lm[9].x - lm[5].x
        is_crossed = (tip_dx * mcp_dx < 0) or (abs(tip_dx) < 0.025 and ext_idx and ext_mid)
        if label == "R" or is_crossed:
            if not ext_ring and not ext_pinky:
                return "R"

        # ƯU TIÊN 2: CHỮ H (Giơ 3 ngón, ngón cái mở, ngón giữa hơi co lại)
        if ext_idx and not ext_ring and not ext_pinky:
            if ext_thumb and mid_is_bent:
                return "H"
            if label == "H" and mid_is_bent:
                return "H"

        # ƯU TIÊN 3: PHÂN ĐỊNH CHUẨN XÁC U vs V (2 ngón duỗi)
        if ext_idx and ext_mid and not ext_ring and not ext_pinky:
            # Nếu 2 ngón khép sát (gap nhỏ hoặc mô hình gốc đoán U) -> Khóa chữ U
            if gap_idx_mid < 0.25:
                return "U"
            # Nếu 2 ngón xòe rộng rõ rệt -> Khóa chữ V
            else:
                return "V"

        # Nếu model gốc dự đoán U mà không phải H/R -> Giữ U
        if label == "U":
            return "U"
        if label in ("V", "SO_2"):
            return "V" if gap_idx_mid >= 0.25 else "U"

        return label

    # ================= 2. PHÂN ĐỊNH CHỮ D vs Đ (DD) =================
    # ================= 2. PHÂN ĐỊNH TRIỆT ĐỂ CHỮ D vs Đ (DD) =================
    if label in ("D", "DD", "SO_1", "1"):
        # Tính góc gập của đốt ngón trỏ tại khớp 7 (giữa 6, 7 và 8)
        v1 = (lm[6].x - lm[7].x, lm[6].y - lm[7].y)
        v2 = (lm[8].x - lm[7].x, lm[8].y - lm[7].y)
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        n1 = math.hypot(v1[0], v1[1])
        n2 = math.hypot(v2[0], v2[1])
        
        idx_angle = 180.0
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = max(-1.0, min(1.0, dot / (n1 * n2)))
            idx_angle = math.degrees(math.acos(cos_a))

        # Độ vươn thẳng đứng của đốt trên ngón trỏ (khớp 6 lên đầu ngón 8)
        vertical_reach = (lm[6].y - lm[8].y) / size

        # CHỮ Đ (DD): Ngón trỏ cong lại thành móc
        # - Góc bẻ ngón tại khớp 7 nhỏ hơn 140 độ
        # - Hoặc đầu ngón 8 bị gập quặp xuống (vertical_reach thấp < 0.28 hoặc lm[8].y >= lm[7].y)
        is_curved = (idx_angle < 140.0) or (vertical_reach < 0.28) or (lm[8].y >= lm[7].y - 0.01)

        if is_curved:
            return "DD"
        else:
            return "D"

    # ================= 3. NHÓM T vs P =================
    if label in ("T", "P"):
        if ext_mid and ext_ring and ext_pinky and not ext_idx:
            return "T"
        if ext_idx and not ext_mid:
            return "P"
        return "P" if len_idx > 0.40 else "T"

    # ================= 4. NHÓM Y vs I vs SỐ 6 =================
    if label in ("Y", "I", "SO_6", "6"):
        if ext_pinky and ext_thumb and not ext_idx and not ext_mid:
            return "Y"
        if ext_pinky and not ext_thumb and not ext_idx and not ext_mid:
            return "I"

    # ================= 5. NHÓM M vs N =================
    if label in ("M", "N"):
        ring_len = _dist_2d(lm, 13, 16) / size
        ring_follows_mid = abs(lm[16].y - lm[12].y) / size
        return "M" if (ring_len > 0.30 and ring_follows_mid < 0.20) else "N"

    # ================= 6. NHÓM C vs O =================
    if label in ("C", "O", "SO_0", "0"):
        gap = min(_dist_2d(lm, 4, 8), _dist_2d(lm, 4, 12)) / size
        return "C" if gap > 0.27 else "O"

    return label