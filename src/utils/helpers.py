"""
Tiện ích dùng chung cho hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt (QIPEDC 2020).
- Phân định U vs V vs H vs R dứt khoát:
  + U: 2 ngón dựng đứng, khép sát song song.
  + V: 2 ngón dựng đứng, xòe tách rõ rệt.
  + H: 2 ngón chĩa ngang sang bên.
  + R: 2 ngón bắt chéo đè lên nhau.
- Tự động khóa toàn bộ nhãn SPACE tĩnh.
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
# 3. CAMERA DIRECTSHOW & MEDIAPIPE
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
        max_num_hands=2,             # Bật 2 tay để nhận diện từ ngữ động 2 tay
        model_complexity=1,
        min_detection_confidence=0.60,
        min_tracking_confidence=0.60
    )


# ---------------------------------------------------------
# 4. DRAW VIETNAMESE TEXT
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
# 5. HÌNH HỌC VÀ TRẠNG THÁI NGÓN TAY
# ---------------------------------------------------------
def _dist_2d(lm, a, b):
    return float(math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y))


def _hand_size(lm):
    return max(_dist_2d(lm, 0, 9), 1e-6)


def _hv_metrics(lm):
    """Đo độ tách của hai ngón trỏ-giữa và hướng chung của chúng."""
    size = _hand_size(lm)
    ix, iy = lm[8].x - lm[5].x, lm[8].y - lm[5].y
    mx, my = lm[12].x - lm[9].x, lm[12].y - lm[9].y
    ni, nm = math.hypot(ix, iy), math.hypot(mx, my)
    if ni < 1e-6 or nm < 1e-6:
        return {"v_score": 0.5, "gap": 0.0, "angle": 0.0, "vertical": 1.0}

    cosv = max(-1.0, min(1.0, (ix * mx + iy * my) / (ni * nm)))
    angle = math.degrees(math.acos(cosv))
    gap = _dist_2d(lm, 8, 12) / size

    gap_s = min(1.0, max(0.0, (gap - 0.18) / 0.20))
    ang_s = min(1.0, max(0.0, (angle - 8.0) / 20.0))
    v_score = 0.5 * gap_s + 0.5 * ang_s

    sx, sy = ix + mx, iy + my
    vertical = abs(sy) / max(abs(sx), 1e-6)
    return {"v_score": v_score, "gap": gap, "angle": angle, "vertical": vertical}


HV_FEATURE_NAMES = [
    "gap_tips", "angle", "gap_mcp", "len_idx", "len_mid", "ext_idx", "ext_mid",
    "ext_ring", "ext_pinky", "thumb_idx", "thumb_mid", "thumb_ring",
    "idx_dx", "idx_dy", "mid_dx", "mid_dy", "finger_dir", "axis_dir",
]


def hv_features(lm):
    size = _hand_size(lm)
    ix, iy = (lm[8].x - lm[5].x) / size, (lm[8].y - lm[5].y) / size
    mx, my = (lm[12].x - lm[9].x) / size, (lm[12].y - lm[9].y) / size
    ax, ay = (lm[9].x - lm[0].x) / size, (lm[9].y - lm[0].y) / size
    ni, nm = math.hypot(ix, iy), math.hypot(mx, my)
    angle = 0.0 if (ni < 1e-6 or nm < 1e-6) else math.degrees(math.acos(max(-1.0, min(1.0, (ix * mx + iy * my) / (ni * nm)))))
    finger_dir = math.degrees(math.atan2(-(iy + my), abs(ix + mx)))
    axis_dir = math.degrees(math.atan2(-ay, abs(ax)))
    return [
        _dist_2d(lm, 8, 12) / size, angle, _dist_2d(lm, 5, 9) / size,
        _dist_2d(lm, 5, 8) / size, _dist_2d(lm, 9, 12) / size,
        _dist_2d(lm, 0, 8) / size, _dist_2d(lm, 0, 12) / size,
        _dist_2d(lm, 0, 16) / size, _dist_2d(lm, 0, 20) / size,
        _dist_2d(lm, 4, 5) / size, _dist_2d(lm, 4, 9) / size, _dist_2d(lm, 4, 13) / size,
        abs(ix), iy, abs(mx), my, finger_dir, axis_dir,
    ]


_hv_cache = {"loaded": False, "cfg": None}


def reload_hv_model():
    _hv_cache["loaded"] = False
    _hv_cache["cfg"] = None


def _load_hv_model():
    if not _hv_cache["loaded"]:
        _hv_cache["loaded"] = True
        c = load_labels_config().get("hv_classifier")
        if (isinstance(c, dict) and all(k in c for k in ("mean", "std", "w", "b"))
                and len(c["w"]) == len(HV_FEATURE_NAMES)):
            _hv_cache["cfg"] = c
    return _hv_cache["cfg"]


def predict_hv(lm):
    c = _load_hv_model()
    if c is None:
        return None
    try:
        x = np.asarray(hv_features(lm), dtype=np.float64)
        mean = np.asarray(c["mean"], dtype=np.float64)
        std = np.maximum(np.asarray(c["std"], dtype=np.float64), 1e-6)
        z = float(np.dot((x - mean) / std, np.asarray(c["w"], dtype=np.float64)) + float(c["b"]))
        p_v = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        return ("V", p_v) if p_v >= 0.5 else ("H", 1.0 - p_v)
    except Exception:
        return None


def fit_hv_classifier(samples_h, samples_v, group_size=30):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return False, "Thiếu scikit-learn"

    cfg = {}
    if os.path.exists(LABELS_CONFIG_PATH):
        try:
            with open(LABELS_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as exc:
            return False, f"labels_config.json không đọc được ({exc})"

    X = np.asarray(list(samples_h) + list(samples_v), dtype=np.float64)
    y = np.asarray([0] * len(samples_h) + [1] * len(samples_v))
    groups = np.concatenate([
        np.arange(len(samples_h)) // group_size,
        1000 + np.arange(len(samples_v)) // group_size,
    ])

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    n_splits = max(2, min(5, len(np.unique(groups))))
    acc = float(cross_val_score(clf, X, y, cv=GroupKFold(n_splits=n_splits), groups=groups).mean())
    clf.fit(X, y)
    scaler, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]

    cfg["hv_classifier"] = {
        "features": HV_FEATURE_NAMES,
        "mean": [float(v) for v in scaler.mean_],
        "std": [float(v) for v in scaler.scale_],
        "w": [float(v) for v in lr.coef_[0]],
        "b": float(lr.intercept_[0]),
        "cv_accuracy": round(acc, 4),
    }
    try:
        with open(LABELS_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        return False, f"Không ghi được labels_config.json ({exc})"
    return True, acc


def hv_debug(lm):
    m = _hv_metrics(lm)
    text = f"gap={m['gap']:.2f} goc={m['angle']:.0f} dung={m['vertical']:.1f}"
    res = predict_hv(lm)
    if res is not None:
        text += f" | HVmodel={res[0]}({res[1] * 100:.0f}%)"
    return text


# ---------------------------------------------------------
# 6. BỘ PHÂN ĐỊNH HÌNH HỌC CHUẨN XÁC
# ---------------------------------------------------------
def refine_static_label(landmarks, model_label):
    """
    Tinh chỉnh nhãn dựa trên hình thái học thực tế:
    - Phân định rõ U vs V vs H vs R:
      + Nếu 2 ngón bắt chéo -> R.
      + Nếu chĩa ngang sang bên -> H.
      + Nếu dựng đứng: xòe rộng -> V, khép sát -> U.
    - Phân định T vs P, D vs DD, L vs DD, M vs N, I vs Y, C vs O.
    """
    lm = landmarks
    label = str(model_label).strip().upper()
    size = _hand_size(lm)

    # 1. CẶP U vs R vs V vs H:
    if label in ("U", "R", "V", "H"):
        # Ưu tiên kiểm tra chữ R (bắt chéo 2 ngón)
        base_dx = lm[9].x - lm[5].x
        tip_dx = lm[12].x - lm[8].x
        if label == "R" or (base_dx * tip_dx < 0) or (lm[12].x < lm[8].x and abs(tip_dx) < 0.02):
            return "R"

        # Ưu tiên kiểm tra bộ phân loại H/V đã hiệu chuẩn bằng phím 1/2/3
        hv = predict_hv(lm)
        if hv is not None:
            hv_label, hv_p = hv
            if hv_p >= 0.70 and hv_label in ("H", "V"):
                return hv_label

        # Vector hướng trục: Ngón trỏ (5->8) và Ngón giữa (9->12)
        dx_total = abs(lm[8].x - lm[5].x) + abs(lm[12].x - lm[9].x)
        dy_total = abs(lm[8].y - lm[5].y) + abs(lm[12].y - lm[9].y)

        # CHỮ H: Chĩa ngang sang bên rõ rệt
        if dx_total > dy_total * 0.80:
            return "H"

        # CHỮ DỰNG ĐỨNG: Phân định dứt khoát V vs U dựa vào khoảng cách 2 đầu ngón
        gap_tips = _dist_2d(lm, 8, 12) / size
        if gap_tips >= 0.23:
            return "V"
        else:
            return "U"

    # 2. CẶP T vs P:
    if label in ("T", "P"):
        index_len = _dist_2d(lm, 5, 8) / size
        if index_len > 0.42:
            return "P"
        return "T"

    # 3. CẶP D vs DD (Đ):
    if label in ("D", "DD"):
        dist_thumb_to_mid_tip = _dist_2d(lm, 4, 12) / size
        dist_thumb_cross_idx = _dist_2d(lm, 4, 6) / size

        if dist_thumb_to_mid_tip < 0.20:
            return "D"
        if dist_thumb_cross_idx < 0.26:
            return "DD"
        return label

    # 4. CẶP L vs DD (Đ):
    if label == "L":
        dist_thumb_cross_idx = _dist_2d(lm, 4, 6) / size
        if dist_thumb_cross_idx < 0.22:
            return "DD"
        return "L"

    # 5. CẶP M vs N:
    if label in ("M", "N"):
        ring_len = _dist_2d(lm, 13, 16) / size
        ring_follows_mid = abs(lm[16].y - lm[12].y) / size
        if ring_len > 0.30 and ring_follows_mid < 0.20:
            return "M"
        return "N"

    # 6. CẶP I vs Y:
    if label in ("I", "Y"):
        thumb_spread = _dist_2d(lm, 4, 5) / size
        return "Y" if thumb_spread > 0.35 else "I"

    # 7. CẶP C vs O:
    if label in ("C", "O"):
        gap = min(_dist_2d(lm, 4, 8), _dist_2d(lm, 4, 12)) / size
        return "C" if gap > 0.27 else "O"

    return label