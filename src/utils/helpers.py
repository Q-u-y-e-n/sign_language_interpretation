"""
Các hàm tiện ích dùng chung cho toàn bộ hệ thống nhận diện ngôn ngữ ký hiệu tiếng Việt.
- Tự động phát hiện và bỏ qua OBS Virtual Camera (dựa trên ảnh tĩnh tuyệt đối + nền xanh OBS).
- Thử tuần tự cả 3 backend (mặc định CAP_ANY, CAP_DSHOW, CAP_MSMF) để mở đúng webcam thật.
- Chuẩn hóa đường dẫn model, cấu hình nhãn.
- Gộp các nhãn trùng ký hiệu (O/SO_0, D/SO_1, V/SO_2, W/SO_3, B/SO_4, Y/SO_6) về MỘT nhãn chuẩn.
- Hậu xử lý hình học bàn tay tĩnh cho các cặp chữ dễ nhầm (U/V/H/R, D/L, I/Y, C/O, M/N),
  có hiệu chỉnh tỉ lệ khung hình và "vùng chết" (không chắc thì giữ nguyên kết quả của model).
"""
import os
import json
import math
import time
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

STATIC_MODEL_PATH = os.path.join("saved_models", "static_model.pkl")
DYNAMIC_MODEL_PATH = os.path.join("saved_models", "dynamic_model.pkl")
DYNAMIC_SCALER_PATH = os.path.join("saved_models", "dynamic_scaler.pkl")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# =====================================================================
# NHÃN KÝ HIỆU TĨNH: GỘP NHÃN TRÙNG, NHÓM DỄ NHẦM
# =====================================================================
# Các nhãn dưới đây là CÙNG MỘT hình tay (chữ cái trùng số đếm).
SIGN_ALIAS = {
    "SO_0": "O",
    "SO_1": "D",
    "SO_2": "V",
    "SO_3": "W",
    "SO_4": "B",
    "SO_6": "Y",
}

# Nhãn chuẩn -> chữ số (dùng cho chế độ SỐ ĐẾM)
SIGN_TO_DIGIT = {
    "O": "0", "D": "1", "V": "2", "W": "3", "B": "4",
    "SO_5": "5", "Y": "6", "SO_7": "7", "SO_8": "8", "SO_9": "9",
}

# Ký hiệu chỉ dùng cho số, không có chữ cái tương ứng
DIGIT_ONLY_SIGNS = {"SO_5", "SO_7", "SO_8", "SO_9"}

# Các nhóm dễ nhầm (đã dùng nhãn chuẩn, không còn SO_x)
CONFUSABLE_GROUPS = [
    {"U", "V", "H", "R"},
    {"T", "P"},
    {"D", "DD", "L"},
    {"M", "N"},
    {"I", "Y"},
    {"C", "O"},
]

# ---- Ngưỡng hình học (điểm khởi đầu, cần tinh chỉnh theo dữ liệu thật của bạn) ----
H_AXIS_RATIO = 1.35        # trục 2 ngón nằm ngang -> H
UV_R_CROSS_MAX = 0.35      # khoảng cách ngang 2 đầu ngón <= ngưỡng -> hai ngón bắt chéo (R)
UV_U_MIN, UV_U_MAX = 0.65, 1.20   # 2 ngón khép -> U
UV_V_MIN = 1.50            # 2 ngón tách rộng -> V
L_ANGLE_MIN = 65.0         # góc ngón cái - ngón trỏ >= -> L (ngón cái dang ngang)
D_ANGLE_MAX = 45.0         # góc <= -> D (ngón cái chụm về các ngón còn lại)
Y_THUMB_MIN = 0.75         # ngón cái dang xa lòng bàn tay -> Y
I_THUMB_MAX = 0.55         # ngón cái gập sát lòng bàn tay -> I
O_GAP_MAX = 0.22           # đầu ngón cái chạm đầu ngón trỏ -> O
C_GAP_MIN = 0.40           # hở rõ -> C
M_T_MIN = 0.66             # ngón cái nằm về phía ngón út -> M (3 ngón phủ)
N_T_MAX = 0.50             # ngón cái nằm về phía ngón trỏ -> N (2 ngón phủ)


def canonical_sign(label):
    """Đưa mọi nhãn về dạng chuẩn: 'SO_2'/'2'/'V' -> 'V', 'Đ' -> 'DD', '5' -> 'SO_5'."""
    key = str(label).strip().upper()
    if key == "Đ":
        key = "DD"
    if key.isdigit():
        key = "SO_" + key
    return SIGN_ALIAS.get(key, key)


def group_of(label):
    key = canonical_sign(label)
    for g in CONFUSABLE_GROUPS:
        if key in g:
            return g
    return {key}


def merge_probabilities(classes, proba):
    """
    Cộng dồn xác suất của các nhãn trùng ký hiệu về nhãn chuẩn.
    Ví dụ V=0.30, SO_2=0.30, U=0.40 -> V=0.60, U=0.40 (trước đây argmax chọn nhầm U).
    """
    merged = {}
    for c, p in zip(classes, proba):
        k = canonical_sign(c)
        merged[k] = merged.get(k, 0.0) + float(p)
    return merged


def geometry_metrics(landmarks, aspect=1.0):
    """
    Các số đo hình học của một bàn tay (đã nhân tỉ lệ khung hình cho trục x
    để khoảng cách ngang/dọc không bị méo).
    """
    lm = landmarks

    def P(i):
        return (lm[i].x * aspect, lm[i].y)

    def vec(a, b):
        pa, pb = P(a), P(b)
        return (pb[0] - pa[0], pb[1] - pa[1])

    def dist(a, b):
        v = vec(a, b)
        return math.hypot(v[0], v[1])

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1]

    def ext(tip, pip, ratio=1.15):
        return dist(tip, 0) > dist(pip, 0) * ratio

    def curled(tip, pip, ratio=1.10):
        return dist(tip, 0) < dist(pip, 0) * ratio

    hand_size = max(dist(0, 9), 1e-4)
    m = {
        "idx_ext": ext(8, 6),
        "mid_ext": ext(12, 10),
        "pinky_ext": ext(20, 18),
        "idx_curled": curled(8, 6),
        "mid_curled": curled(12, 10),
        "ring_curled": curled(16, 14),
    }

    # Trục của cặp ngón trỏ + giữa
    tip_mid = ((P(8)[0] + P(12)[0]) / 2, (P(8)[1] + P(12)[1]) / 2)
    mcp_mid = ((P(5)[0] + P(9)[0]) / 2, (P(5)[1] + P(9)[1]) / 2)
    m["axis_dx"] = tip_mid[0] - mcp_mid[0]
    m["axis_dy"] = tip_mid[1] - mcp_mid[1]

    # Độ tách ngang giữa 2 đầu ngón trỏ/giữa, đo theo khoảng cách 2 khớp gốc (5-9)
    lat = vec(5, 9)
    lat_len2 = dot(lat, lat)
    if lat_len2 > 1e-10:
        m["uv_ratio"] = (dot(vec(5, 12), lat) - dot(vec(5, 8), lat)) / lat_len2
    else:
        m["uv_ratio"] = 0.0

    # Góc giữa hướng ngón trỏ (5->8) và hướng ngón cái (2->4)
    v1, v2 = vec(5, 8), vec(2, 4)
    n = math.hypot(*v1) * math.hypot(*v2)
    if n > 1e-10:
        cosang = max(-1.0, min(1.0, dot(v1, v2) / n))
        m["angle_ld"] = math.degrees(math.acos(cosang))
    else:
        m["angle_ld"] = 0.0

    # Khoảng cách đầu ngón cái tới tâm lòng bàn tay
    cx = sum(P(i)[0] for i in (0, 5, 9, 13, 17)) / 5
    cy = sum(P(i)[1] for i in (0, 5, 9, 13, 17)) / 5
    m["thumb_d"] = math.hypot(P(4)[0] - cx, P(4)[1] - cy) / hand_size

    # Khoảng hở giữa đầu ngón cái và đầu ngón trỏ
    m["gap"] = dist(4, 8) / hand_size

    # Vị trí đầu ngón cái dọc theo đường khớp gốc 5 -> 17
    base = vec(5, 17)
    b2 = dot(base, base)
    m["t_mn"] = dot(vec(5, 4), base) / b2 if b2 > 1e-10 else 0.5

    return m


def refine_static_label(landmarks, top_label, aspect=1.0):
    """
    Tinh chỉnh hình học cho các cặp chữ tĩnh dễ nhầm. Chỉ đổi nhãn TRONG CÙNG NHÓM,
    và chỉ khi số đo nằm rõ ràng ở một phía; vùng lưng chừng giữ nguyên nhãn của model.
    """
    lbl = canonical_sign(top_label)
    if landmarks is None:
        return lbl

    try:
        m = geometry_metrics(landmarks, aspect)
    except Exception:
        return lbl

    if lbl in ("U", "V", "H", "R"):
        if m["idx_ext"] and m["mid_ext"] and m["ring_curled"]:
            if abs(m["axis_dx"]) > abs(m["axis_dy"]) * H_AXIS_RATIO:
                return "H"
            r = m["uv_ratio"]
            if r <= UV_R_CROSS_MAX and lbl in ("R", "U"):
                return "R"
            if r >= UV_V_MIN:
                return "V"
            if UV_U_MIN <= r <= UV_U_MAX:
                return "U"
        return lbl

    if lbl in ("D", "DD", "L"):
        if m["idx_ext"] and m["mid_curled"]:
            if m["angle_ld"] >= L_ANGLE_MIN:
                return "L"
            if m["angle_ld"] <= D_ANGLE_MAX:
                return "D" if lbl == "L" else lbl
        return lbl

    if lbl in ("I", "Y"):
        if m["pinky_ext"] and m["idx_curled"] and m["mid_curled"] and m["ring_curled"]:
            if m["thumb_d"] >= Y_THUMB_MIN:
                return "Y"
            if m["thumb_d"] <= I_THUMB_MAX:
                return "I"
        return lbl

    if lbl in ("C", "O"):
        if m["gap"] <= O_GAP_MAX:
            return "O"
        if m["gap"] >= C_GAP_MIN:
            return "C"
        return lbl

    if lbl in ("M", "N"):
        if m["t_mn"] >= M_T_MIN:
            return "M"
        if m["t_mn"] <= N_T_MAX:
            return "N"
        return lbl

    return lbl


# =====================================================================
# CAMERA
# =====================================================================
def _is_obs_placeholder(frame1, frame2=None):
    """
    Phát hiện màn hình chờ của OBS Virtual Camera:
    1. Nền xanh đặc trưng của OBS (Hue 95-135) chiếm tỷ lệ lớn.
    2. Nếu có 2 frame liên tiếp: ảnh tĩnh tuyệt đối (sai khác trung bình < 0.5) do không có nhiễu cảm biến.
    """
    if frame1 is None or frame1.size == 0:
        return True

    hsv = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
    blue_mask = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 60)
    blue_ratio = float(np.mean(blue_mask))

    if frame2 is not None and frame2.shape == frame1.shape:
        diff = float(np.mean(cv2.absdiff(frame1, frame2)))
        if diff < 0.5 and blue_ratio > 0.25:
            return True

    return blue_ratio > 0.35


def _try_open_index(idx, width, height):
    """Thử mở một cổng camera qua 3 chế độ: mặc định (CAP_ANY), CAP_DSHOW và CAP_MSMF."""
    backends = [None, cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [None]
    for be in backends:
        cap = cv2.VideoCapture(int(idx)) if be is None else cv2.VideoCapture(int(idx), be)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        frames = []
        for _ in range(8):
            ok, fr = cap.read()
            if ok and fr is not None and fr.size > 0:
                frames.append(fr)
            time.sleep(0.03)

        if frames:
            return cap, frames
        cap.release()
    return None, []


def open_camera(preferred_index=None, width=640, height=480):
    """
    Mở webcam thông minh:
    - Nếu truyền preferred_index: mở trực tiếp cổng đó.
    - Nếu preferred_index is None: quét cổng 0..4, tự động bỏ qua OBS Virtual Camera để chọn webcam thật.
    """
    if preferred_index is not None:
        cap, _ = _try_open_index(preferred_index, width, height)
        return cap

    obs_fallback = None
    for idx in range(5):
        cap, frames = _try_open_index(idx, width, height)
        if cap is None:
            continue

        f_first = frames[0]
        f_last = frames[-1] if len(frames) >= 2 else None

        if _is_obs_placeholder(f_first, f_last):
            print(f"[Camera] Bỏ qua cổng #{idx} (Phát hiện OBS Virtual Camera đang tắt)")
            if obs_fallback is None:
                obs_fallback = cap
            else:
                cap.release()
            continue

        print(f"[Camera] Đã kết nối Webcam thật tại cổng #{idx}")
        if obs_fallback is not None:
            obs_fallback.release()
        return cap

    return obs_fallback


def create_hands(static_mode=False, max_hands=2):
    return mp_hands.Hands(
        static_image_mode=static_mode,
        max_num_hands=max_hands,
        model_complexity=1,
        min_detection_confidence=0.72,
        min_tracking_confidence=0.72,
    )

def load_labels_config():
    candidates = [
        "labels_config.json",
        os.path.join("config", "labels_config.json"),
        os.path.join("src", "config", "labels_config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[Cảnh báo] Lỗi đọc {path}: {e}")
    return {"dynamic_labels": {}}


def draw_texts(frame, items):
    """
    Vẽ văn bản tiếng Việt có dấu lên khung hình OpenCV bằng Pillow.
    items: list of (text, (x, y), (b, g, r), font_size)
    """
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font_paths = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    base_font = next((p for p in font_paths if os.path.exists(p)), None)

    for text, pos, bgr, size in items:
        try:
            font = ImageFont.truetype(base_font, size) if base_font else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        rgb_color = (bgr[2], bgr[1], bgr[0])
        draw.text(pos, str(text), font=font, fill=rgb_color)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)