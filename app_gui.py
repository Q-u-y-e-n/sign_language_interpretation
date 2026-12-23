"""
Ứng dụng Dịch Ngôn ngữ Ký hiệu Tiếng Việt & Chuyển thành Giọng nói (TTS).

Bản sửa lỗi dấu thanh:
  * Vẽ dấu thanh KHÔNG còn đi qua MotionSegmenter. Dùng ToneStrokeRecorder riêng
    (IDLE -> ARMED -> DRAWING) ghi trọn vẹn nét vẽ của đầu ngón út (khớp 20),
    chỉ chốt khi ngón út dừng đủ lâu / mất tư thế / hết thời gian.
  * Phải giữ yên ngón út một chút (ARMED) rồi mới vẽ => đổi hình tay sang chữ khác
    không còn bị hiểu nhầm là dấu.
  * Trong lúc ARMED/DRAWING: tầng tĩnh + segmenter bị tắt, trạng thái không bị ghi đè,
    vẽ vệt đường đi của ngón út lên video.
  * Từ động không bao giờ sinh dấu thanh.
Chạy: python app_gui.py        (VSL_DEBUG=0 để tắt log)
"""
import os
import sys
import io
import json
import time
import math
import pickle
import threading
import warnings
from collections import deque, Counter
warnings.filterwarnings('ignore')

import cv2
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk
from gtts import gTTS
import pygame

sys.path.append(os.path.abspath("."))
from src.preprocessing.normalizer import extract_and_normalize_landmarks
from src.preprocessing.dynamic_features import (
    LandmarkSmoother, landmarks_to_frame, MotionSegmenter, finalize_segment,
    analyze_trajectory, analyze_handshape_and_bimanual, analyze_bimanual_motion,
    predict_dynamic_scores, build_dynamic_prototypes, DEFAULT_EXCLUDED_LABELS,
)
from src.utils.vietnamese_engine import (
    apply_static_char, apply_mark_to_text, apply_word, normalize_vsl_sentence,
)
from src.utils.helpers import (
    STATIC_MODEL_PATH, DYNAMIC_MODEL_PATH, DYNAMIC_SCALER_PATH,
    open_camera, create_hands, load_labels_config, refine_static_label,
    mp_hands, mp_drawing,
)

DYNAMIC_META_PATH = os.path.join("saved_models", "dynamic_meta.json")
DEBUG = os.environ.get("VSL_DEBUG", "1") != "0"

NUM_TO_ALPHA_MAP = {
    "SO_0": "O", "0": "O",
    "SO_1": "D", "1": "D",
    "SO_2": "V", "2": "V",
    "SO_3": "W", "3": "W",
    "SO_4": "B", "4": "B",
    "SO_6": "Y", "6": "Y",
}

ALPHA_TO_NUM_MAP = {
    "O": "0", "SO_0": "0", "0": "0",
    "D": "1", "SO_1": "1", "1": "1",
    "V": "2", "SO_2": "2", "2": "2",
    "W": "3", "SO_3": "3", "3": "3",
    "B": "4", "SO_4": "4", "4": "4",
    "SO_5": "5", "5": "5",
    "SO_6": "6", "6": "6", "Y": "6",
    "SO_7": "7", "7": "7",
    "SO_8": "8", "8": "8",
    "SO_9": "9", "9": "9",
}

EQUIV_PAIRS = [
    {"O", "SO_0", "0"},
    {"D", "SO_1", "1"},
    {"V", "SO_2", "2"},
    {"W", "SO_3", "3"},
    {"B", "SO_4", "4"},
    {"Y", "SO_6", "6"},
]

MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG'}
# Quy tắc ghép tắt ký hiệu tĩnh + dấu thanh -> từ hoàn chỉnh
TONE_SHORTHAND_RULES = {
    ("H", "NANG"): "Hẹn",
}
ALL_VIET_VOWELS = set("AĂÂEÊIOÔƠUƯYÁẮẤÉẾÍÓỐỚÚỨÝÀẰẦÈỀÌÒỒỜÙỪỲẢẲẨẺỂỈỎỔỞỦỬỶÃẴẪẼỄĨÕỖỠŨỮỸẠẶẬẸỆỊỌỘỢỤỰỴ")
DROP_HAND_SPACE_DELAY = 0.95
REPEAT_NUM_COOLDOWN = 0.95

TWO_HAND_MIN_DIST = 0.06
TONE_GUARD_FRAMES = 8
MAX_WORD_SEG_FRAMES = 60

# ---------------- Tham số vẽ dấu thanh (đơn vị: "cỡ bàn tay" = dist(cổ tay, khớp 9)) ----------------
ARM_HOLD_FRAMES = 3        # giữ ngón út ~0.1s là hiện chấm vàng SẴN SÀNG (không bị trượt sang từ động)
ARM_STILL_SPEED = 0.07     # cho phép tay hơi rung nhẹ lúc giữ ngón út chuẩn bị vẽ
ARM_WAIT_SEC = 1.1         # sau khi hiện chấm vàng có 1.1s để bắt đầu vẽ; đứng yên lâu hơn -> nhập chữ I
DRAW_START_DISP = 0.09     # từ chấm vàng chỉ cần di chuyển nhẹ là vào DRAWING ngay
STILL_SPEED = 0.020        # hạ ngưỡng đứng yên để không bị ngắt nét giữa chừng khi vẽ chậm hoặc cua góc
END_STILL_SEC = 0.55       # dừng hẳn 0.55s mới chốt để không bị ngắt sớm khi vẽ dấu Ngã/Hỏi
MAX_TONE_SEC = 4.0         # nét vẽ dài nhất
POSE_GAP_MAX = 14          # số khung được phép mất tư thế ngón út giữa chừng khi vẽ nhanh
MAX_WRIST_DRIFT = 6.0      # cho phép di chuyển cả bàn tay tự nhiên khi vẽ dấu
TONE_MIN_FRAMES = 8
TONE_MIN_STROKE = 0.22     # độ dài nét tối thiểu (cỡ tay, loại bỏ rung tay khi gõ chữ tĩnh)
TONE_PREROLL = 6           # số khung trước lúc bắt đầu vẽ đưa vào chuỗi đặc trưng
RELEASE_FRAMES = 4         # số khung mất tư thế ngón út để coi là đã "thả"


def equiv_set(label):
    key = str(label).strip().upper()
    for g in EQUIV_PAIRS:
        if key in g:
            return g
    return {key}


def dynamic_kind(label, dyn_cfg):
    kind = dyn_cfg.get(label, {}).get("type")
    if kind is None:
        kind = "mark" if label in MARK_LABELS else "word"
    return kind


_TONE_COMBINING = {"SAC": "\u0301", "HUYEN": "\u0300", "HOI": "\u0309", "NGA": "\u0303", "NANG": "\u0323"}
_ALL_TONE_CHARS = set(_TONE_COMBINING.values())
_PLAIN_VOWELS = set("aăâeêioôơuưy")
_MODIFIED_VOWELS = set("ăâêôơư")


def _strip_tone_char(ch):
    import unicodedata
    d = unicodedata.normalize("NFD", ch)
    d = "".join(c for c in d if c not in _ALL_TONE_CHARS)
    return unicodedata.normalize("NFC", d)


def _fallback_apply_mark(text, label):
    """Dự phòng: tự đặt dấu thanh lên từ cuối theo quy tắc đặt dấu tiếng Việt (kiểu mới)."""
    import unicodedata
    comb = _TONE_COMBINING.get(label)
    s = str(text)
    if comb is None or not s.strip():
        return s
    stripped = s.rstrip()
    trailing = s[len(stripped):]
    start = stripped.rfind(" ") + 1
    head, word = stripped[:start], stripped[start:]
    if not word:
        return s

    chars = [_strip_tone_char(c) for c in word]
    low = [c.lower() for c in chars]
    is_v = [c in _PLAIN_VOWELS for c in low]

    if len(low) >= 2 and low[0] == "q" and low[1] == "u":
        is_v[1] = False
    if len(low) >= 3 and low[0] == "g" and low[1] == "i" and is_v[2]:
        is_v[1] = False

    idxs = [i for i, v in enumerate(is_v) if v]
    if not idxs:
        return s
    cluster = [idxs[-1]]
    for i in reversed(idxs[:-1]):
        if i == cluster[0] - 1:
            cluster.insert(0, i)
        else:
            break

    target = None
    modified = [i for i in cluster if low[i] in _MODIFIED_VOWELS]
    if len(cluster) == 1:
        target = cluster[0]
    elif modified:
        target = modified[-1]
    elif len(cluster) == 2:
        has_final = cluster[-1] < len(chars) - 1
        pair = low[cluster[0]] + low[cluster[1]]
        if has_final or pair in ("oa", "oe", "uy"):
            target = cluster[1]
        else:
            target = cluster[0]
    else:
        target = cluster[len(cluster) // 2]

    chars[target] = unicodedata.normalize("NFC", chars[target] + comb)
    return head + "".join(chars) + trailing


def apply_dynamic(label, text, dyn_cfg):
    kind = dynamic_kind(label, dyn_cfg)
    if kind == "mark":
        s = str(text)
        stripped = s.rstrip()
        if stripped:
            trailing = s[len(stripped):]
            start = stripped.rfind(" ") + 1
            head, last_word = stripped[:start], stripped[start:]
            shorthand = TONE_SHORTHAND_RULES.get((last_word.upper(), str(label).upper()))
            if shorthand is not None:
                new_text = head + shorthand + trailing
                if DEBUG:
                    print(f"[MARK-RULE] {last_word} + {label}: '{text}' -> '{new_text}'")
                return new_text
        try:
            new_text = apply_mark_to_text(text, label)
        except Exception as ex:
            print(f"[MARK] apply_mark_to_text báo lỗi: {ex}")
            new_text = text
        if new_text == text:
            fb = _fallback_apply_mark(text, label)
            if DEBUG:
                print(f"[MARK] engine KHÔNG đổi chữ ({label}) '{text}' -> dự phòng: '{fb}'")
            new_text = fb
        elif DEBUG:
            print(f"[MARK] {label}: '{text}' -> '{new_text}'")
        return new_text
    word = dyn_cfg.get(label, {}).get("text") or label.replace("_", " ")
    return apply_word(text, word)


def _last_word_has_vowel(text):
    s = str(text).strip()
    if not s:
        return False
    last_word = s.split()[-1].upper()
    return any(ch in ALL_VIET_VOWELS for ch in last_word)


def _last_word_can_take_tone(text):
    """Cho phép vẽ dấu nếu từ cuối có nguyên âm HOẶC nằm trong quy tắc ghép tắt (vd: H + NANG -> Hẹn)."""
    s = str(text).strip()
    if not s:
        return False
    last_word = s.split()[-1].upper()
    if any(last_word == w for w, _ in TONE_SHORTHAND_RULES):
        return True
    return _last_word_has_vowel(text)


def _is_pinky_pose(landmarks):
    """Bàn tay duỗi NGÓN ÚT (khớp 20), gập ngón trỏ + giữa (áp út nới nhẹ theo giải phẫu) và không xòe ngón cái."""
    try:
        wrist = landmarks[0]
        d_pinky_tip = math.hypot(landmarks[20].x - wrist.x, landmarks[20].y - wrist.y)
        d_pinky_pip = math.hypot(landmarks[18].x - wrist.x, landmarks[18].y - wrist.y)
        if d_pinky_tip <= d_pinky_pip * 1.08:
            return False

        # Ngón trỏ (8) và ngón giữa (12) phải gập rõ; ngón áp út (16) nới nhẹ vì dễ bị kéo theo ngón út
        for tip, pip, lim in ((8, 6, 1.22), (12, 10, 1.22), (16, 14, 1.34)):
            d_tip = math.hypot(landmarks[tip].x - wrist.x, landmarks[tip].y - wrist.y)
            d_pip = math.hypot(landmarks[pip].x - wrist.x, landmarks[pip].y - wrist.y)
            if d_tip > d_pip * lim:
                return False

        # Loại trừ tư thế chữ Y (ngón cái xòe rộng sang ngang)
        palm_len = max(math.hypot(landmarks[9].x - wrist.x, landmarks[9].y - wrist.y), 1e-4)
        thumb_spread = math.hypot(landmarks[4].x - landmarks[5].x, landmarks[4].y - landmarks[5].y) / palm_len
        if thumb_spread > 0.75:
            return False

        return True
    except Exception:
        return False


def _is_pinky_pose_loose(landmarks):
    """Tư thế ngón út nới lỏng khi ĐÃ vào ARMED/DRAWING để không bị ngắt nét lúc nghiêng/vẩy tay vẽ."""
    try:
        wrist = landmarks[0]
        d_pinky_tip = math.hypot(landmarks[20].x - wrist.x, landmarks[20].y - wrist.y)
        d_pinky_pip = math.hypot(landmarks[18].x - wrist.x, landmarks[18].y - wrist.y)
        if d_pinky_tip <= d_pinky_pip * 1.02:
            return False

        curled = 0
        for tip, pip in ((8, 6), (12, 10), (16, 14)):
            d_tip = math.hypot(landmarks[tip].x - wrist.x, landmarks[tip].y - wrist.y)
            d_pip = math.hypot(landmarks[pip].x - wrist.x, landmarks[pip].y - wrist.y)
            if d_tip <= d_pip * 1.32:
                curled += 1
        return curled >= 2
    except Exception:
        return False


def _is_inverted_mn_pose(landmarks):
    """Tư thế úp bàn tay chúc ngón xuống dưới (chữ M hoặc N)."""
    try:
        down_cnt = 0
        for mcp_i, tip_i in ((5, 8), (9, 12), (13, 16)):
            if landmarks[tip_i].y > landmarks[mcp_i].y + 0.032:
                down_cnt += 1
        return down_cnt >= 2
    except Exception:
        return False


def _hand_scale(landmarks, aspect):
    """Cỡ bàn tay = khoảng cách cổ tay -> khớp 9 (gốc ngón giữa)."""
    s = math.hypot((landmarks[9].x - landmarks[0].x) * aspect, landmarks[9].y - landmarks[0].y)
    return max(s, 0.03)


def _resample_path(pts, n_points=16):
    """Lấy mẫu lại quỹ đạo thành n_points điểm cách đều nhau để khử rung khi đếm số lần đổi chiều."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = cum[-1]
    if total < 1e-6:
        return pts[:1]
    targets = np.linspace(0.0, total, n_points)
    out = np.column_stack([
        np.interp(targets, cum, pts[:, 0]),
        np.interp(targets, cum, pts[:, 1]),
    ])
    return out


def _geometric_mark(pts):
    """
    Phân loại hình học theo đặc trưng nét dấu thanh tiếng Việt (y hướng xuống):
      NẶNG (.) : nét chấm dọc ngắn, bề ngang hẹp.
      SẮC  (/) : nét thẳng hướng lên trên.
      HUYỀN(\) : nét thẳng hướng xuống dưới.
      NGÃ  (~) : nét lượn sóng theo phương NGANG (rộng ngang hơn cao: span_x > 1.25 * span_y).
      HỎI  (?) : nét móc cong theo phương DỌC / gần vuông (cao hơn hoặc gần bằng rộng).
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 4:
        return None, 0.0
    diffs = np.diff(pts, axis=0)
    L = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if L < 1e-6:
        return None, 0.0
    d = pts[-1] - pts[0]
    straight = float(np.linalg.norm(d)) / L

    span_x = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    span_y = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    down_drop = float(np.max(pts[:, 1]) - pts[0, 1])

    # 1. Dấu Nặng: chấm gọn xuống dưới rõ rệt (tránh rung tay nhỏ bị nhận thành dấu Nặng)
    max_span = max(span_x, span_y)
    if max_span <= 0.75 and down_drop >= 0.16:
        # Nếu là nét chéo thẳng đi lên rõ rệt thì vẫn là Sắc, còn lại chấm gọn là Nặng
        if not (straight >= 0.75 and d[1] < -0.15):
            return "NANG", 0.60

    # 2. Dấu Sắc / Huyền: nét thẳng
    if straight >= 0.65:
        return ("SAC" if d[1] < 0 else "HUYEN"), 0.55

    # 3. Phân biệt Dấu Ngã (~) và Dấu Hỏi (?) trên quỹ đạo đã làm mượt (16 điểm)
    smooth_pts = _resample_path(pts, n_points=16)
    s_diffs = np.diff(smooth_pts, axis=0)
    dy_thr = max(0.03, 0.06 * span_y)
    rev_y, last_sign = 0, 0
    for dy in s_diffs[:, 1]:
        if abs(dy) < dy_thr:
            continue
        sg = 1 if dy > 0 else -1
        if last_sign != 0 and sg != last_sign:
            rev_y += 1
        last_sign = sg

    ratio_xy = span_x / max(span_y, 1e-6)
    # Dấu Ngã (~): lượn sóng ngang rõ rệt (rộng hơn cao đáng kể)
    if ratio_xy >= 1.35:
        return "NGA", 0.55
    if ratio_xy >= 1.15 and rev_y >= 2:
        return "NGA", 0.50
    # Dấu Hỏi (?): dáng móc đứng/cong (cao hơn hoặc gần bằng rộng)
    return "HOI", 0.50


class ToneStrokeRecorder:
    """
    Máy trạng thái ghi nét vẽ dấu thanh bằng đầu ngón út.
      IDLE    : đếm số khung giữ tư thế ngón út đứng yên.
      ARMED   : sẵn sàng; chờ đầu ngón út bắt đầu dịch chuyển (cổ tay đứng yên).
      DRAWING : ghi toàn bộ nét; chỉ chốt khi ngón út dừng đủ lâu / mất tư thế / hết giờ.
    update() trả về None | ("expired",) | ("cancel", lý_do) | ("finish", dữ_liệu)
    """
    IDLE, ARMED, DRAWING = "IDLE", "ARMED", "DRAWING"

    def __init__(self):
        self.preroll = deque(maxlen=TONE_PREROLL)
        self.reset()

    def reset(self):
        self.state = self.IDLE
        self.hold = 0
        self.anchor = None
        self.wrist_anchor = None
        self.armed_time = 0.0
        self.draw_start = 0.0
        self.path = []
        self.scales = []
        self.frames = []
        self.raws = []
        self.still_since = None
        self.still_count = 0
        self.gap = 0
        self.last_tip = None
        self.preroll.clear()

    def update(self, now, tip, wrist, scale, pose_strict, pose_loose, can_tone, frame42, raw_hands):
        speed = 0.0 if self.last_tip is None else \
            math.hypot(tip[0] - self.last_tip[0], tip[1] - self.last_tip[1]) / scale
        self.last_tip = tip

        # ---------------- IDLE ----------------
        if self.state == self.IDLE:
            self.preroll.append((frame42, raw_hands))
            if can_tone and pose_strict and speed <= ARM_STILL_SPEED:
                self.hold += 1
                if self.hold >= ARM_HOLD_FRAMES:
                    self.state = self.ARMED
                    self.anchor = tip
                    self.wrist_anchor = wrist
                    self.armed_time = now
                    self.gap = 0
            else:
                self.hold = 0
            return None

        # ---------------- ARMED ----------------
        if self.state == self.ARMED:
            self.preroll.append((frame42, raw_hands))
            if not can_tone:
                self.reset()
                return ("cancel", "text")
            self.gap = 0 if pose_loose else self.gap + 1
            if self.gap > POSE_GAP_MAX:
                self.reset()
                return ("cancel", "pose")

            tip_disp = math.hypot(tip[0] - self.anchor[0], tip[1] - self.anchor[1]) / scale
            if tip_disp >= DRAW_START_DISP:
                self.state = self.DRAWING
                self.draw_start = now
                self.frames = [f for f, _ in self.preroll]
                self.raws = [r for _, r in self.preroll]
                self.path = [self.anchor, tip]
                self.scales = [scale, scale]
                self.still_since, self.still_count, self.gap = None, 0, 0
                return None
            if now - self.armed_time > ARM_WAIT_SEC:
                self.reset()
                return ("expired",)
            return None

        # ---------------- DRAWING ----------------
        self.frames.append(frame42)
        self.raws.append(raw_hands)
        self.path.append(tip)
        self.scales.append(scale)
        self.gap = 0 if pose_loose else self.gap + 1

        w_drift = math.hypot(wrist[0] - self.wrist_anchor[0], wrist[1] - self.wrist_anchor[1]) / scale
        if w_drift > MAX_WRIST_DRIFT:
            self.reset()
            return ("cancel", "wrist")

        if speed < STILL_SPEED:
            if self.still_since is None:
                self.still_since = now
            self.still_count += 1
        else:
            self.still_since = None
            self.still_count = 0

        done = (
            self.gap > POSE_GAP_MAX
            or (self.still_since is not None and now - self.still_since >= END_STILL_SEC)
            or (now - self.draw_start > MAX_TONE_SEC)
        )
        if not done:
            return None

        cut = max(self.still_count - 3, 0)          # bỏ phần đuôi đứng yên
        frames = self.frames[:len(self.frames) - cut] if cut else list(self.frames)
        raws = self.raws[:len(self.raws) - cut] if cut else list(self.raws)
        path = self.path[:len(self.path) - cut] if cut else list(self.path)
        scale_avg = float(np.mean(self.scales)) if self.scales else scale
        data = {"frames": frames, "raws": raws, "path": path, "scale": scale_avg}
        self.reset()
        return ("finish", data)

    @property
    def drawing(self):
        return self.state == self.DRAWING


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class SignLanguageApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Hệ Thống Dịch Ngôn Ngữ Ký Hiệu Tiếng Việt")
        self.geometry("1280x740")
        self.resizable(False, False)

        self.init_tts()
        self.load_models()

        self.current_text = ""
        self.active_spelled_word = False
        self.last_token_was_word = False
        self.awaiting_post_word_shift = False
        self.post_word_anchor = None
        self.result_msg = ("", 0.0)

        self.input_mode = "ALPHA"
        self.show_landmarks = True
        self.stable_label = ""
        self.stable_counter = 0
        self.last_added_label = ""
        self.last_added_dynamic = ""
        self.last_dynamic_time = 0.0
        self.freeze_static_timer = 0
        self.post_static_tone_guard = 0
        self.two_hand_cooldown = 0
        self.tracked_wrist = None
        self.hand_counts_in_seg = []
        self.seg_raw_hands = []

        self.spelling_lock = False
        self.last_static_time = 0.0
        self.rearticulated_dip = False
        self.hand_enter_time = 0.0

        self.hand_absent_start_time = None
        self.space_inserted_on_drop = False

        # --- vẽ dấu thanh ---
        self.tone_rec = ToneStrokeRecorder()
        self.tone_need_release = False          # phải hạ tư thế ngón út trước khi vẽ lại
        self.block_static_until_release = False  # chặn nhập chữ tĩnh (I/Y) ngay sau khi vẽ dấu
        self.pinky_lost_run = 0
        self.trail = []                          # vệt đường vẽ (toạ độ aspect) để hiển thị
        self.trail_until = 0.0

        self.smoother_h1 = LandmarkSmoother(min_alpha=0.45, max_alpha=0.92, speed_scale=22.0)
        self.smoother_h2 = LandmarkSmoother(min_alpha=0.45, max_alpha=0.92, speed_scale=22.0)

        self.segmenter = MotionSegmenter()
        self.segmenter.start_thr = 0.028
        self.segmenter.stop_thr = 0.015
        self.segmenter.required_stop_frames = 3

        self.prob_buf = deque(maxlen=4)
        self.vote_buf = deque(maxlen=4)
        self.recent_wrist_norm = deque(maxlen=5)

        self.cap = None
        self.hands_detector = None
        self.is_running = True

        self.setup_ui()
        self.bind_keyboard_shortcuts()
        self.start_camera()

    def bind_keyboard_shortcuts(self):
        self.bind("<KeyPress-n>", lambda e: self.toggle_mode())
        self.bind("<KeyPress-N>", lambda e: self.toggle_mode())
        self.bind("<Tab>", self._on_tab_toggle)

    def _on_tab_toggle(self, event):
        self.toggle_mode()
        return "break"

    def init_tts(self):
        try:
            pygame.mixer.init()
            self.tts_available = True
        except Exception as e:
            print(f"[Cảnh báo Audio] Khởi tạo pygame.mixer thất bại: {e}")
            self.tts_available = False

    def action_normalize_vsl(self):
        raw_text = self.txt_result.get("1.0", "end-1c").strip()
        if not raw_text:
            return
        normalized = normalize_vsl_sentence(raw_text)
        self.current_text = normalized
        self.update_textbox()
        self.lbl_action.configure(text="Đã chuẩn hóa câu tiếng Việt!")

    def speak_text(self):
        raw_text = self.txt_result.get("1.0", "end-1c").strip()
        if not raw_text:
            return
        spoken_text = normalize_vsl_sentence(raw_text)
        self.current_text = spoken_text
        self.update_textbox()

        def _speak():
            try:
                tts = gTTS(text=spoken_text, lang='vi', slow=False)
                fp = io.BytesIO()
                tts.write_to_fp(fp)
                fp.seek(0)

                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()

                pygame.mixer.music.load(fp)
                pygame.mixer.music.play()
            except Exception:
                try:
                    import pyttsx3
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 140)
                    engine.say(spoken_text)
                    engine.runAndWait()
                    engine.stop()
                except Exception as ex:
                    print(f"[Lỗi TTS]: {ex}")

        threading.Thread(target=_speak, daemon=True).start()

    def load_models(self):
        try:
            with open(STATIC_MODEL_PATH, "rb") as f:
                self.static_model = pickle.load(f)
            self.classes = [str(c) for c in self.static_model.classes_]
            self.expected_dim = getattr(self.static_model, "n_features_in_", 63)
        except Exception as e:
            print(f"[Lỗi] Nạp static model thất bại: {e}")
            self.static_model = None

        try:
            with open(DYNAMIC_MODEL_PATH, "rb") as f:
                self.dyn_model = pickle.load(f)
            with open(DYNAMIC_SCALER_PATH, "rb") as f:
                self.dyn_scaler = pickle.load(f)
            self.dyn_expected_dim = getattr(self.dyn_scaler, "n_features_in_", 469)
            dyn_cls = getattr(self.dyn_model, "classes_", None)
            if dyn_cls is None and hasattr(self.dyn_model, "estimator"):
                dyn_cls = self.dyn_model.estimator.classes_
            model_classes = {
                str(c).strip().upper() for c in dyn_cls
                if str(c).strip().upper() not in DEFAULT_EXCLUDED_LABELS
            } if dyn_cls is not None else set()
        except Exception as e:
            print(f"[Lỗi] Nạp dynamic model thất bại: {e}")
            self.dyn_model, self.dyn_scaler = None, None
            self.dyn_expected_dim = 469
            model_classes = set()

        self.hand_count_map = {}
        data_root_hint = None
        if os.path.exists(DYNAMIC_META_PATH):
            try:
                with open(DYNAMIC_META_PATH, "r", encoding="utf-8") as f:
                    meta_data = json.load(f)
                for k, v in meta_data.get("hand_count_map", {}).items():
                    if k.strip().upper() not in DEFAULT_EXCLUDED_LABELS:
                        self.hand_count_map[k.strip().upper()] = v
                data_root_hint = meta_data.get("data_root")
            except Exception:
                pass

        self.dyn_prototypes = build_dynamic_prototypes(
            scaler=self.dyn_scaler,
            exclude_labels=DEFAULT_EXCLUDED_LABELS,
            data_root=data_root_hint
        )
        for lbl, pdata in self.dyn_prototypes.items():
            if "hands" in pdata:
                self.hand_count_map[lbl] = int(pdata["hands"])

        self.cfg = load_labels_config()
        self.dyn_cfg = self.cfg.get("dynamic_labels", {})
        for k, v in self.dyn_cfg.items():
            k_up = k.strip().upper()
            if k_up not in DEFAULT_EXCLUDED_LABELS and "hands" in v:
                self.hand_count_map[k_up] = int(v["hands"])

        self.dyn_classes = (model_classes | set(self.dyn_prototypes.keys())) - DEFAULT_EXCLUDED_LABELS
        self.ALL_DYNAMIC_WORDS = {
            c for c in self.dyn_classes if c != "REST" and c not in MARK_LABELS
        }

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=58, uniform="main_cols")
        self.grid_columnconfigure(1, weight=42, uniform="main_cols")
        self.grid_rowconfigure(0, weight=1)

        self.left_frame = ctk.CTkFrame(self, corner_radius=15)
        self.left_frame.grid(row=0, column=0, padx=(15, 8), pady=15, sticky="nsew")
        self.left_frame.grid_propagate(False)

        self.cam_label = ctk.CTkLabel(self.left_frame, text="")
        self.cam_label.pack(expand=True, fill="both", padx=10, pady=(10, 6))

        self.progress_bar = ctk.CTkProgressBar(self.left_frame, orientation="horizontal", height=10)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", padx=20, pady=(0, 12))

        self.right_frame = ctk.CTkFrame(self, corner_radius=15)
        self.right_frame.grid(row=0, column=1, padx=(8, 15), pady=15, sticky="nsew")
        self.right_frame.grid_propagate(False)

        self.status_title = ctk.CTkLabel(
            self.right_frame, text="TRẠNG THÁI NHẬN DIỆN",
            font=("Arial", 14, "bold"), text_color="#A0A0A0"
        )
        self.status_title.pack(anchor="w", padx=20, pady=(18, 0))

        self.lbl_action = ctk.CTkLabel(
            self.right_frame, text="Đang chờ ký hiệu...",
            font=("Arial", 19, "bold"), text_color="#00E5FF",
            wraplength=470, justify="left"
        )
        self.lbl_action.pack(anchor="w", padx=20, pady=(6, 4))

        self.lbl_top3 = ctk.CTkLabel(
            self.right_frame, text="Độ tin cậy: --",
            font=("Arial", 12), text_color="#B0BEC5",
            wraplength=470, justify="left"
        )
        self.lbl_top3.pack(anchor="w", padx=20, pady=(0, 6))

        self.lbl_mode_badge = ctk.CTkLabel(
            self.right_frame,
            text="Chế độ: [CHỮ CÁI + TỪ ĐỘNG]  •  Nhấn [N] hoặc [Tab] sang Số đếm",
            font=("Arial", 13, "bold"),
            text_color="#4DD0E1"
        )
        self.lbl_mode_badge.pack(anchor="w", padx=20, pady=(0, 10))

        top_btn_bar = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        top_btn_bar.pack(fill="x", padx=20, pady=(0, 12))

        self.btn_mode = ctk.CTkButton(
            top_btn_bar,
            text="🔄 Đổi Chữ / Số [N]",
            height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00897B",
            hover_color="#00695C",
            command=self.toggle_mode
        )
        self.btn_mode.pack(side="left", expand=True, fill="x", padx=(0, 6))

        self.btn_landmarks = ctk.CTkButton(
            top_btn_bar,
            text="🖐 Điểm bàn tay: [BẬT]",
            height=38,
            font=("Arial", 13, "bold"),
            fg_color="#1E88E5",
            hover_color="#1565C0",
            command=self.toggle_landmarks
        )
        self.btn_landmarks.pack(side="left", expand=True, fill="x", padx=(6, 0))

        self.res_title = ctk.CTkLabel(
            self.right_frame, text="VĂN BẢN ĐÃ DỊCH",
            font=("Arial", 14, "bold"), text_color="#A0A0A0"
        )
        self.res_title.pack(anchor="w", padx=20, pady=(4, 0))

        self.txt_result = ctk.CTkTextbox(
            self.right_frame, height=230, font=("Arial", 24, "bold"), wrap="word"
        )
        self.txt_result.pack(fill="both", expand=True, padx=20, pady=(8, 12))
        self.txt_result.insert("1.0", "")

        self.btn_grammar = ctk.CTkButton(
            self.right_frame, text="✨ Chuẩn hóa câu tiếng Việt (Cú pháp VSL)",
            height=38, font=("Arial", 13, "bold"),
            fg_color="#5E35B1", hover_color="#4527A0",
            command=self.action_normalize_vsl
        )
        self.btn_grammar.pack(fill="x", padx=20, pady=(0, 10))

        self.btn_frame = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        self.btn_frame.pack(fill="x", padx=20, pady=(0, 20))

        self.btn_speak = ctk.CTkButton(
            self.btn_frame, text="🔊 Phát âm tiếng Việt", height=44,
            font=("Arial", 15, "bold"),
            fg_color="#00C853", hover_color="#009624", command=self.speak_text
        )
        self.btn_speak.pack(side="left", expand=True, fill="x", padx=(0, 6))

        self.btn_backspace = ctk.CTkButton(
            self.btn_frame, text="⌫ Xóa ký tự", height=44,
            font=("Arial", 14, "bold"),
            fg_color="#D50000", hover_color="#9B0000", command=self.action_backspace
        )
        self.btn_backspace.pack(side="left", expand=True, fill="x", padx=6)

        self.btn_clear = ctk.CTkButton(
            self.btn_frame, text="🗑 Xóa hết", height=44,
            font=("Arial", 14, "bold"),
            fg_color="#37474F", hover_color="#263238", command=self.action_clear
        )
        self.btn_clear.pack(side="left", expand=True, fill="x", padx=(6, 0))

    def toggle_landmarks(self):
        self.show_landmarks = not self.show_landmarks
        if self.show_landmarks:
            self.btn_landmarks.configure(
                text="🖐 Điểm bàn tay: [BẬT]", fg_color="#1E88E5", hover_color="#1565C0"
            )
        else:
            self.btn_landmarks.configure(
                text="🖐 Điểm bàn tay: [TẮT]", fg_color="#455A64", hover_color="#37474F"
            )

    def _reset_tone_state(self):
        self.tone_rec.reset()
        self.tone_need_release = False
        self.block_static_until_release = False
        self.pinky_lost_run = 0
        self.trail = []
        self.trail_until = 0.0

    def action_backspace(self):
        self.current_text = self.txt_result.get("1.0", "end-1c")
        if self.current_text:
            self.current_text = self.current_text[:-1]
            self.last_token_was_word = False
            self.awaiting_post_word_shift = False
            self.active_spelled_word = _last_word_can_take_tone(self.current_text)
            self.update_textbox()

    def action_clear(self):
        self.current_text = ""
        self.active_spelled_word = False
        self.last_token_was_word = False
        self.awaiting_post_word_shift = False
        self.post_word_anchor = None
        self.last_added_label = ""
        self.last_added_dynamic = ""
        self.spelling_lock = False
        self.rearticulated_dip = False
        self.space_inserted_on_drop = False
        self._reset_tone_state()
        self.update_textbox()

    def toggle_mode(self):
        self.input_mode = "NUM" if self.input_mode == "ALPHA" else "ALPHA"
        if self.input_mode == "NUM":
            self.lbl_mode_badge.configure(
                text="Chế độ: [SỐ ĐẾM 0-9]  •  Nhấn [N] hoặc [Tab] về Chữ cái",
                text_color="#FFD54F"
            )
        else:
            self.lbl_mode_badge.configure(
                text="Chế độ: [CHỮ CÁI + TỪ ĐỘNG]  •  Nhấn [N] hoặc [Tab] sang Số đếm",
                text_color="#4DD0E1"
            )
        self.segmenter.reset()
        self._reset_tone_state()
        self.prob_buf.clear()
        self.vote_buf.clear()
        self.stable_counter = 0
        self.stable_label = ""
        self.last_added_label = ""
        self.rearticulated_dip = False

    def update_textbox(self):
        self.txt_result.delete("1.0", "end")
        self.txt_result.insert("1.0", self.current_text)

    def start_camera(self):
        self.cap = open_camera()
        self.hands_detector = create_hands()
        self.update_video_frame()

    def select_consistent_hands(self, hands_list, prev_wrist, aspect):
        """Có 2 tay: tay chính = tay bên TRÁI ảnh (khớp thứ tự lúc huấn luyện)."""
        if not hands_list:
            return None, None, None
        if len(hands_list) == 1:
            chosen = hands_list[0]
            wrist = (chosen.landmark[0].x * aspect, chosen.landmark[0].y)
            return chosen, None, wrist

        a, b = hands_list[0], hands_list[1]
        if a.landmark[0].x > b.landmark[0].x:
            a, b = b, a
        wrist = (a.landmark[0].x * aspect, a.landmark[0].y)
        return a, b, wrist

    def _recent_wrist_span(self):
        if len(self.recent_wrist_norm) < 3:
            return 0.0
        xs = [p[0] for p in self.recent_wrist_norm]
        ys = [p[1] for p in self.recent_wrist_norm]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    def _refine_vietnamese_static(self, landmarks, mapped_char):
        if self.input_mode != "ALPHA":
            return mapped_char
        try:
            if mapped_char in ("M", "N"):
                down_extended = []
                for mcp_i, pip_i, tip_i in ((5, 6, 8), (9, 10, 12), (13, 14, 16)):
                    mcp_y = landmarks[mcp_i].y
                    pip_y = landmarks[pip_i].y
                    tip_y = landmarks[tip_i].y
                    is_down = (tip_y > mcp_y + 0.04) and (tip_y > pip_y + 0.015)
                    down_extended.append(is_down)
                if down_extended[0] and down_extended[1]:
                    return "M" if down_extended[2] else "N"

            if mapped_char in ("A", "S"):
                thumb_tip_x = landmarks[4].x
                index_pip_x = landmarks[6].x
                pinky_pip_x = landmarks[18].x
                mid_x = 0.5 * (index_pip_x + pinky_pip_x)
                if abs(thumb_tip_x - index_pip_x) < abs(thumb_tip_x - mid_x) * 0.85:
                    return "A"
        except Exception:
            pass
        return mapped_char

    def _map_static_to_mode(self, refined_label):
        if self.input_mode == "ALPHA":
            if refined_label in NUM_TO_ALPHA_MAP:
                return NUM_TO_ALPHA_MAP[refined_label]
            if str(refined_label).startswith("SO_") or str(refined_label).isdigit():
                return ""
            return refined_label
        else:
            if refined_label in ALPHA_TO_NUM_MAP:
                return ALPHA_TO_NUM_MAP[refined_label]
            if str(refined_label).startswith("SO_"):
                digit = refined_label.replace("SO_", "")
                return digit if digit.isdigit() else ""
            if str(refined_label).isdigit():
                return str(refined_label)
            return ""

    # ------------------------------------------------------------------
    # ĐÁNH GIÁ NÉT VẼ DẤU THANH
    # ------------------------------------------------------------------
    def _evaluate_tone_stroke(self, data, has_dyn_engine):
        """Trả về (label | None, conf, thông_báo_lỗi)."""
        frames, raws, path, scale = data["frames"], data["raws"], data["path"], data["scale"]
        pts = np.asarray(path, dtype=np.float64) / max(scale, 1e-6)
        n = len(frames)
        L = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0

        if DEBUG:
            print(f"[TONE-REC] frames={n} path_len={L:.2f} (cỡ tay) scale={scale:.3f}")
        if n < TONE_MIN_FRAMES or L < TONE_MIN_STROKE:
            return None, 0.0, "Nét vẽ quá ngắn, hãy vẽ lại dấu..."

        scores = {}
        if has_dyn_engine:
            try:
                seq = finalize_segment(frames, seg_h2=None)
                traj = analyze_trajectory(frames)
                hand_meta = analyze_handshape_and_bimanual(raws)
                if hand_meta is not None:
                    hand_meta["bi"] = None
                if seq is not None and traj is not None:
                    scores, _ = predict_dynamic_scores(
                        self.dyn_model, self.dyn_scaler, seq[:self.dyn_expected_dim], traj,
                        had_two_hands=False,
                        hand_count_map=self.hand_count_map,
                        mark_labels=MARK_LABELS,
                        hand_meta=hand_meta,
                        prototypes=self.dyn_prototypes,
                        user_prototypes=None,
                        prior_weights=None,
                    )
            except Exception as ex:
                print(f"[TONE-REC] Lỗi dự đoán model: {ex}")
                scores = {}

        mark_scores = {m: float(scores.get(m, 0.0)) for m in MARK_LABELS}
        total = sum(mark_scores.values())
        ranked = sorted(mark_scores.items(), key=lambda kv: kv[1], reverse=True)
        top3 = " | ".join(f"{self.dyn_cfg.get(k, {}).get('name', k)}: {v*100:.0f}%" for k, v in ranked[:3])
        self.lbl_top3.configure(text=f"Dấu ngón út: {top3}")

        # Phân tích hình học hỗ trợ phân biệt: Nặng (chấm dọc ngắn), Sắc (thẳng), Ngã (lượn sóng), Hỏi (móc cong)
        span_x = float(np.max(pts[:, 0]) - np.min(pts[:, 0])) if len(pts) > 1 else 0.0
        span_y = float(np.max(pts[:, 1]) - np.min(pts[:, 1])) if len(pts) > 1 else 0.0
        down_drop = float(np.max(pts[:, 1]) - pts[0, 1]) if len(pts) > 1 else 0.0
        max_span = max(span_x, span_y)
        diag = math.hypot(span_x, span_y)
        d_vec = pts[-1] - pts[0] if len(pts) > 1 else np.zeros(2)
        straight = (float(np.linalg.norm(d_vec)) / L) if L > 1e-6 else 0.0
        waviness = (L / diag) if diag > 1e-6 else 1.0
        # Dấu Nặng thực sự: nét chấm dọc ngắn, biên độ ngang hẹp (không cướp nét dấu Hỏi có đường đi dài)
        is_vertical_tap = (
            L < 0.95
            and max_span <= 0.55
            and down_drop >= 0.16
            and span_x <= max(0.22, 0.60 * span_y)
        )
        # Dấu Ngã bị model nhầm sang Sắc: nét lượn sóng ngang rõ (dấu Sắc thật luôn thẳng với wave ~ 1.0–1.15)
        is_wavy_nga = (waviness >= 1.45 or straight < 0.58) and (span_x >= 1.15 * span_y)
        is_strong_wavy_nga = (waviness >= 1.65) and (span_x >= 1.25 * span_y)

        if total >= 0.03:
            best, best_p = ranked[0]
            second_p = ranked[1][1]
            share = best_p / total
            share2 = second_p / total
            if DEBUG:
                print("[TONE-REC] " + " ".join(f"{k}={v:.2f}" for k, v in ranked) +
                      f" share={share:.2f} share2={share2:.2f} span=({span_x:.2f},{span_y:.2f}) wave={waviness:.2f}")
            # Chỉ chuyển HOI -> NANG khi thực sự là nét chấm dọc ngắn và HOI không áp đảo mạnh
            if best == "HOI" and is_vertical_tap and best_p < 0.35 and mark_scores.get("NANG", 0.0) >= 0.05:
                return "NANG", max(mark_scores.get("NANG", 0.0), 0.55), ""
            # Chống nhầm dấu Ngã (~) thành dấu Sắc (/): nét Sắc phải thẳng, còn nét lượn sóng ngang là Ngã
            if best == "SAC" and (
                is_strong_wavy_nga or (is_wavy_nga and mark_scores.get("NGA", 0.0) >= 0.08)
            ):
                return "NGA", max(mark_scores.get("NGA", 0.0), 0.55), ""
            # Chấp nhận model nếu đủ tự tin HOẶC áp đảo tuyệt đối trong nhóm 5 dấu thanh (share >= 0.70)
            if (best_p >= 0.08 and share >= 0.38 and (share - share2) >= 0.06) or (
                best_p >= 0.025 and share >= 0.70 and (share - share2) >= 0.35
            ):
                return best, best_p, ""
            # Không return None sớm: rơi xuống kiểm tra hình học dự phòng

        geo, gconf = _geometric_mark(pts)
        if DEBUG:
            print(f"[TONE-REC] model không cho điểm dấu -> hình học: {geo}")
        if geo is not None:
            return geo, gconf, ""
        return None, 0.0, "Nét vẽ ngón út chưa rõ, hãy vẽ lại dấu..."

    def _apply_tone_result(self, label, conf, now):
        self.current_text = self.txt_result.get("1.0", "end-1c")
        prev_last = (self.current_text.strip().split() or [''])[-1].upper()
        is_shorthand = (prev_last, str(label).upper()) in TONE_SHORTHAND_RULES
        self.current_text = apply_dynamic(label, self.current_text, self.dyn_cfg)
        self.update_textbox()
        name = self.dyn_cfg.get(label, {}).get("name", label)
        last_word = (self.current_text.strip().split() or [''])[-1]
        if is_shorthand:
            msg = f"Đã dịch quy tắc: {prev_last} + {name} ({conf*100:.0f}%) → {last_word}"
            self.active_spelled_word = False
            self.last_token_was_word = True
            self.spelling_lock = False
        else:
            msg = f"Đã bỏ dấu: {name} ({conf*100:.0f}%) → {last_word}"
            self.spelling_lock = True
        self.freeze_static_timer = 14
        self.post_static_tone_guard = TONE_GUARD_FRAMES
        self.last_static_time = now
        self.last_added_dynamic = label
        self.last_dynamic_time = now
        return msg

    # ------------------------------------------------------------------
    def update_video_frame(self):
        if not self.is_running:
            return

        ret, frame = (self.cap.read() if self.cap is not None else (False, None))
        if ret and frame is not None:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            aspect = w / h
            now = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.hands_detector.process(rgb)

            multi_hands = list(results.multi_hand_landmarks or [])
            num_hands = len(multi_hands)

            # 1) Chọn & sắp xếp tay trước
            hand, hand2, self.tracked_wrist = self.select_consistent_hands(multi_hands, self.tracked_wrist, aspect)

            # 2) Làm mượt sau khi sắp xếp
            if hand is not None:
                self.smoother_h1.smooth(hand)
            else:
                self.smoother_h1.reset()
            if hand2 is not None:
                self.smoother_h2.smooth(hand2)
            else:
                self.smoother_h2.reset()

            real_two_hands_now = False
            if num_hands >= 2 and hand is not None and hand2 is not None:
                w_dist = math.hypot(
                    (hand.landmark[0].x - hand2.landmark[0].x) * aspect,
                    hand.landmark[0].y - hand2.landmark[0].y
                )
                if w_dist >= TWO_HAND_MIN_DIST:
                    real_two_hands_now = True

            if real_two_hands_now:
                self.two_hand_cooldown = 34

            if self.freeze_static_timer > 0:
                self.freeze_static_timer -= 1
            if self.post_static_tone_guard > 0:
                self.post_static_tone_guard -= 1
            if self.two_hand_cooldown > 0:
                self.two_hand_cooldown -= 1

            if self.spelling_lock and (now - self.last_static_time > 0.85):
                self.spelling_lock = False

            if self.input_mode == "NUM" and self.last_added_label and (now - self.last_static_time >= REPEAT_NUM_COOLDOWN):
                self.last_added_label = ""
                self.rearticulated_dip = False

            action_text = "Đang chờ ký hiệu..."
            progress_val = 0.0
            tone_msg_now = False

            if hand is not None:
                if self.hand_absent_start_time is not None or self.hand_enter_time == 0.0:
                    self.hand_enter_time = now
                self.hand_absent_start_time = None
                self.space_inserted_on_drop = False
                wrist_x = float(hand.landmark[0].x * aspect)
                wrist_y = float(hand.landmark[0].y)
                self.recent_wrist_norm.append((wrist_x, wrist_y))

                if self.awaiting_post_word_shift and self.post_word_anchor is not None:
                    shift_dist = math.hypot(wrist_x - self.post_word_anchor[0], wrist_y - self.post_word_anchor[1])
                    if shift_dist >= 0.065:
                        self.awaiting_post_word_shift = False
                        self.post_word_anchor = None

                if self.show_landmarks and multi_hands:
                    for hl in multi_hands:
                        mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

                frame42 = landmarks_to_frame(hand, aspect)
                frame42_h2 = landmarks_to_frame(hand2 if real_two_hands_now else None, aspect)

                has_dyn_engine = (self.dyn_model is not None) or bool(self.dyn_prototypes)
                live_text = self.txt_result.get("1.0", "end-1c")

                can_tone_now = (
                    self.active_spelled_word
                    and (not self.last_token_was_word)
                    and (self.post_static_tone_guard == 0)
                    and _last_word_can_take_tone(live_text)
                )
                pinky_pose_now = _is_pinky_pose(hand.landmark) and (not real_two_hands_now)
                pinky_pose_loose = _is_pinky_pose_loose(hand.landmark) and (not real_two_hands_now)
                inverted_mn_now = _is_inverted_mn_pose(hand.landmark) and (not real_two_hands_now)

                # --- theo dõi "thả" tư thế ngón út ---
                if pinky_pose_now:
                    self.pinky_lost_run = 0
                else:
                    self.pinky_lost_run += 1
                    if self.pinky_lost_run >= RELEASE_FRAMES:
                        self.tone_need_release = False
                        self.block_static_until_release = False

                # Kiểm tra nhanh xem tư thế hiện tại có phải DAU_MOC (tĩnh) không để tránh bị ToneStrokeRecorder cướp quyền
                is_dau_moc_pose = False
                if (
                    self.input_mode == "ALPHA"
                    and pinky_pose_now
                    and self.tone_rec.state != ToneStrokeRecorder.DRAWING
                    and self.static_model is not None
                    and not real_two_hands_now
                ):
                    try:
                        _vec = extract_and_normalize_landmarks(multi_hands)
                        _proba = self.static_model.predict_proba([_vec[:self.expected_dim]])[0]
                        _top_i = int(np.argmax(_proba))
                        if self.classes[_top_i].strip().upper() == "DAU_MOC" and float(_proba[_top_i]) >= 0.40:
                            is_dau_moc_pose = True
                    except Exception:
                        pass

                # =========================================================
                # TẦNG 0: GHI NÉT VẼ DẤU THANH (ĐỘC LẬP VỚI MotionSegmenter)
                # =========================================================
                tone_possible = (
                    self.input_mode == "ALPHA"
                    and not real_two_hands_now
                    and not inverted_mn_now
                    and not is_dau_moc_pose
                )
                can_tone_eff = can_tone_now and (not self.tone_need_release) and tone_possible

                if tone_possible:
                    lm = hand.landmark
                    tip = (float(lm[20].x * aspect), float(lm[20].y))
                    scale = _hand_scale(lm, aspect)
                    tone_event = self.tone_rec.update(
                        now, tip, (wrist_x, wrist_y), scale,
                        pinky_pose_now, pinky_pose_loose, can_tone_eff, frame42, multi_hands
                    )
                else:
                    if self.tone_rec.state != ToneStrokeRecorder.IDLE or self.tone_rec.hold:
                        self.tone_rec.reset()
                    tone_event = None

                if tone_event is not None:
                    ev = tone_event[0]
                    if ev == "expired":
                        # Không vẽ gì: coi như người dùng muốn giữ ký hiệu tĩnh (I/Y). Không chặn nhập tĩnh.
                        self.tone_need_release = True
                    elif ev == "cancel":
                        self.tone_need_release = True
                        self.block_static_until_release = True
                        if DEBUG:
                            print(f"[TONE-REC] hủy nét vẽ: {tone_event[1]}")
                    elif ev == "finish":
                        data = tone_event[1]
                        self.trail = list(data["path"])
                        self.trail_until = now + 1.0
                        label, conf, err = self._evaluate_tone_stroke(data, has_dyn_engine)
                        self.tone_need_release = True
                        self.block_static_until_release = True
                        if label is not None:
                            action_text = self._apply_tone_result(label, conf, now)
                            self.result_msg = (action_text, now + 1.6)
                        else:
                            action_text = err
                            self.result_msg = (action_text, now + 1.4)
                        tone_msg_now = True
                        self.segmenter.reset()
                        self.hand_counts_in_seg.clear()
                        self.seg_raw_hands.clear()
                        self.prob_buf.clear()
                        self.vote_buf.clear()
                        self.stable_counter, self.stable_label = 0, ""

                tone_state = self.tone_rec.state
                tone_hold_pending = bool(can_tone_eff and pinky_pose_now and tone_state == ToneStrokeRecorder.IDLE)
                tone_busy = (tone_state != ToneStrokeRecorder.IDLE) or tone_hold_pending

                if tone_state == ToneStrokeRecorder.DRAWING:
                    self.trail = list(self.tone_rec.path)
                    self.trail_until = now + 0.3

                # =========================================================
                # TẦNG 1: TỪ ĐỘNG (469 CHIỀU) — không bao giờ sinh dấu thanh
                # =========================================================
                if inverted_mn_now and self.segmenter.recording:
                    self.segmenter.reset()
                    self.hand_counts_in_seg.clear()
                    self.seg_raw_hands.clear()

                if tone_state != ToneStrokeRecorder.IDLE:
                    # đang vẽ dấu: tắt hẳn segmenter
                    if self.segmenter.recording:
                        self.segmenter.reset()
                    self.hand_counts_in_seg.clear()
                    self.seg_raw_hands.clear()
                    finished, finished_h2 = None, None
                    recording = False
                    speed = self.segmenter.speed
                else:
                    hand_settled_in_frame = (now - self.hand_enter_time) >= 0.12
                    can_start = (
                        self.input_mode == "ALPHA"
                        and has_dyn_engine
                        and hand_settled_in_frame
                        and self.freeze_static_timer == 0
                        and not inverted_mn_now
                        and not tone_hold_pending
                        and not tone_msg_now
                    )
                    finished, finished_h2 = self.segmenter.update(
                        frame42,
                        frame42_h2=frame42_h2,
                        allow_start=can_start,
                        allow_pinky_start=False,
                    )
                    recording = self.segmenter.recording
                    speed = self.segmenter.speed

                    if self.input_mode == "NUM":
                        if self.last_added_label and speed > 0.032:
                            self.rearticulated_dip = True
                        self.segmenter.reset()
                        recording = False
                        finished, finished_h2 = None, None
                        self.hand_counts_in_seg.clear()
                        self.seg_raw_hands.clear()
                    else:
                        self.rearticulated_dip = False

                    if recording:
                        self.hand_counts_in_seg.append(2 if real_two_hands_now else 1)
                        self.seg_raw_hands.append(multi_hands)
                        mode_tag = "2 tay" if real_two_hands_now else "1 tay"
                        action_text = f"Đang nhận diện động [{mode_tag}] ({len(self.segmenter.seg)}f)..."
                    elif finished is None:
                        self.hand_counts_in_seg.clear()
                        self.seg_raw_hands.clear()

                    if finished is None and recording and len(self.segmenter.seg) > MAX_WORD_SEG_FRAMES:
                        finished = list(self.segmenter.seg)
                        finished_h2 = list(self.segmenter.seg_h2)
                        self.segmenter.reset()
                        recording = False

                    if recording or speed > 0.026:
                        self.stable_counter, self.stable_label = 0, ""
                        self.prob_buf.clear()
                        self.vote_buf.clear()

                if finished is not None and self.input_mode == "ALPHA":
                    self.stable_counter, self.stable_label = 0, ""
                    self.prob_buf.clear()
                    self.vote_buf.clear()

                    two_hand_frames = sum(1 for c in self.hand_counts_in_seg if c >= 2)
                    total_seg_frames = max(len(self.hand_counts_in_seg), 1)
                    had_two_hands = (two_hand_frames >= 3) and ((two_hand_frames / total_seg_frames) >= 0.50)

                    hand_meta = analyze_handshape_and_bimanual(self.seg_raw_hands)
                    self.hand_counts_in_seg.clear()
                    self.seg_raw_hands.clear()

                    bi = analyze_bimanual_motion(finished, finished_h2) if had_two_hands else None
                    if hand_meta is not None:
                        hand_meta["bi"] = bi

                    seg_len = len(finished)
                    seq = finalize_segment(finished, seg_h2=finished_h2 if had_two_hands else None)
                    traj = analyze_trajectory(finished)

                    is_mn_segment = (hand_meta is not None and hand_meta.get("is_inverted_mn_seg", False)) or inverted_mn_now

                    is_noise_or_drop = False
                    if traj is not None:
                        is_pinky_pt = hand_meta.get("is_pinky_pointing", False) if hand_meta else False
                        tiny_motion = (traj["w_disp"] < 0.014) and (traj["p_disp"] < 0.016) and (traj["i_disp"] < 0.016)
                        is_hand_dropping = (traj["w_dy"] > 0.16) and (traj["end_y"] > 0.88) and not is_pinky_pt
                        hands_touching = bool(had_two_hands and hand_meta and hand_meta.get("min_idx_dist", 1.0) < 0.14)
                        if (tiny_motion and not hands_touching) or is_hand_dropping:
                            is_noise_or_drop = True

                    if DEBUG and traj is not None:
                        print(
                            f"[SEG-WORD] len={seg_len} two={had_two_hands} "
                            f"w_disp={traj['w_disp']:.3f} i_disp={traj['i_disp']:.3f} "
                            f"span=({traj['span_x']:.3f},{traj['span_y']:.3f}) "
                            f"mn={is_mn_segment} drop/noise={is_noise_or_drop}"
                        )
                        if bi is not None:
                            print("[BI] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                      for k, v in bi.items()))

                    if not is_mn_segment and not is_noise_or_drop and seq is not None and has_dyn_engine:
                        seq_in = seq[:self.dyn_expected_dim]
                        scores, _ = predict_dynamic_scores(
                            self.dyn_model, self.dyn_scaler, seq_in, traj,
                            had_two_hands=had_two_hands,
                            hand_count_map=self.hand_count_map,
                            mark_labels=MARK_LABELS,
                            hand_meta=hand_meta,
                            prototypes=self.dyn_prototypes,
                            user_prototypes=None,
                            prior_weights=None,
                        )

                        # Từ động: bỏ hẳn các nhãn dấu thanh
                        word_scores = {k: v for k, v in scores.items() if k not in MARK_LABELS}
                        ranked = sorted(word_scores.items(), key=lambda kv: kv[1], reverse=True)
                        if ranked:
                            label, conf = ranked[0]
                            label2, conf2 = ranked[1] if len(ranked) > 1 else ("", 0.0)
                            kind = dynamic_kind(label, self.dyn_cfg)
                            margin = conf - conf2
                            is_valid = False

                            top3_str = " | ".join(
                                f"{self.dyn_cfg.get(k, {}).get('name', k)}: {v*100:.0f}%"
                                for k, v in ranked[:3] if v > 0.01
                            )
                            if top3_str:
                                self.lbl_top3.configure(text=f"Động [{'2 tay' if had_two_hands else '1 tay'}]: {top3_str}")

                            if label == "REST" and traj is not None and (traj["w_disp"] >= 0.035 or traj["i_disp"] >= 0.042):
                                if conf2 >= 0.25 and label2 != "REST":
                                    label, conf = label2, conf2
                                    kind = dynamic_kind(label, self.dyn_cfg)
                                    margin = conf - conf2

                            is_duplicate_word = (
                                kind == "word"
                                and label == self.last_added_dynamic
                                and (now - self.last_dynamic_time < 2.2)
                            )

                            if not is_duplicate_word and label != "REST" and label in self.ALL_DYNAMIC_WORDS:
                                if had_two_hands:
                                    two_motion = max(
                                        traj["w_disp"] if traj is not None else 0.0,
                                        abs(bi["dyl"]) if bi else 0.0,
                                        abs(bi["dyr"]) if bi else 0.0,
                                        abs(bi["spread"]) if bi else 0.0,
                                    )
                                    if (seg_len >= 6 and conf >= 0.38 and margin >= 0.04
                                            and (label == "TEN_LA" or two_motion >= 0.035)):
                                        is_valid = True
                                else:
                                    w_disp = traj["w_disp"] if traj is not None else 0.0
                                    i_disp = traj["i_disp"] if traj is not None else 0.0

                                    if label == "TOI_1":
                                        if seg_len >= 4 and (w_disp >= 0.015 or i_disp >= 0.018) and conf >= 0.28:
                                            is_valid = True
                                    elif label in ("BAN", "HANH_PHUC"):
                                        if seg_len >= 4 and (w_disp >= 0.024 or i_disp >= 0.030) and conf >= 0.30:
                                            is_valid = True
                                    elif self.spelling_lock:
                                        motion_ok = (seg_len >= 6) and (w_disp >= 0.075) and (i_disp >= 0.085)
                                        if motion_ok and conf >= 0.44 and margin >= 0.04:
                                            is_valid = True
                                    else:
                                        motion_ok = (seg_len >= 4) and (w_disp >= 0.035 or i_disp >= 0.042)
                                        if motion_ok and conf >= 0.32 and margin >= 0.03:
                                            is_valid = True

                            if is_valid:
                                self.current_text = self.txt_result.get("1.0", "end-1c")
                                self.current_text = apply_dynamic(label, self.current_text, self.dyn_cfg)
                                self.update_textbox()

                                name = self.dyn_cfg.get(label, {}).get("name", label)
                                hand_tag = "2 tay" if had_two_hands else "1 tay"
                                action_text = f"Đã dịch [{hand_tag}]: {name} ({conf*100:.0f}%)"
                                self.freeze_static_timer = 26
                                self.spelling_lock = False
                                self.active_spelled_word = False
                                self.last_token_was_word = True
                                self.awaiting_post_word_shift = True
                                self.post_word_anchor = (wrist_x, wrist_y)
                                self.last_added_dynamic = label
                                self.last_dynamic_time = now
                            elif label != "REST" and conf >= 0.25:
                                name = self.dyn_cfg.get(label, {}).get("name", label)
                                action_text = f"Chưa chốt: {name} ({conf*100:.0f}%)"

                # =========================================================
                # TẦNG 2: KÝ HIỆU TĨNH (4 FRAME)
                # =========================================================
                recent_span = self._recent_wrist_span()
                is_strictly_static = (
                    not recording
                    and finished is None
                    and not tone_busy
                    and not self.block_static_until_release
                    and self.freeze_static_timer == 0
                    and not self.awaiting_post_word_shift
                    and (self.two_hand_cooldown == 0 or self.input_mode == "NUM")
                    and not real_two_hands_now
                    and wrist_y < 0.85
                    and speed < 0.024
                    and recent_span < 0.034
                )

                if is_strictly_static and self.static_model is not None:
                    if self.input_mode == "NUM" and self.rearticulated_dip and self.last_added_label:
                        self.last_added_label = ""
                        self.rearticulated_dip = False
                        self.prob_buf.clear()
                        self.vote_buf.clear()

                    vec = extract_and_normalize_landmarks(multi_hands)
                    proba = self.static_model.predict_proba([vec[:self.expected_dim]])[0]
                    self.prob_buf.append(np.asarray(proba, dtype=np.float64))
                    avg = np.mean(self.prob_buf, axis=0)

                    top_idx = int(np.argmax(avg))
                    top_label = self.classes[top_idx]

                    eq = equiv_set(top_label)
                    equiv_conf = float(sum(avg[i] for i, c in enumerate(self.classes) if c.strip().upper() in eq))
                    others = [float(avg[i]) for i, c in enumerate(self.classes) if c.strip().upper() not in eq]
                    margin = equiv_conf - (max(others) if others else 0.0)

                    refined = refine_static_label(hand.landmark, top_label)
                    mapped_char = self._map_static_to_mode(refined)
                    mapped_char = self._refine_vietnamese_static(hand.landmark, mapped_char)

                    if mapped_char and str(mapped_char).upper() != "SPACE":
                        self.vote_buf.append(mapped_char)

                    majority_char = ""
                    majority_count = 0
                    if self.vote_buf:
                        majority_char, majority_count = Counter(self.vote_buf).most_common(1)[0]
                        self.lbl_top3.configure(
                            text=f"Tĩnh: {majority_char} ({equiv_conf*100:.0f}% | chênh lệch {margin*100:.0f}%)"
                        )

                    conf_thr = 0.42 if majority_char == "A" else 0.52
                    margin_thr = 0.09 if majority_char == "A" else 0.13

                    is_recognized = (
                        len(self.prob_buf) >= 3
                        and equiv_conf >= conf_thr
                        and margin >= margin_thr
                        and majority_count >= 3
                    )
                    stat_label = majority_char if is_recognized else ""

                    target_stable = 5 if self.last_token_was_word else 4

                    if is_recognized and stat_label:
                        shown = "Đ" if stat_label in ('DD', 'Đ') else stat_label
                        if stat_label == self.last_added_label:
                            if self.input_mode == "NUM":
                                wait_left = max(0.0, REPEAT_NUM_COOLDOWN - (now - self.last_static_time))
                                action_text = f"Đã nhập: {shown} (nhấp nhẹ tay hoặc giữ {wait_left:.1f}s để lặp)"
                            else:
                                action_text = f"Đã nhập: {shown} (giơ ngón út vẽ dấu hoặc đổi ký hiệu)"
                        else:
                            action_text = f"Đang giữ ký hiệu: {shown} ({equiv_conf*100:.0f}%)"
                            if stat_label == self.stable_label:
                                self.stable_counter += 1
                                progress_val = min(self.stable_counter / target_stable, 1.0)
                                if self.stable_counter >= target_stable:
                                    self.current_text = self.txt_result.get("1.0", "end-1c")
                                    if self.last_token_was_word and self.current_text and not self.current_text.endswith(" "):
                                        self.current_text += " "
                                    self.current_text = apply_static_char(self.current_text, stat_label, mode=self.input_mode)
                                    self.update_textbox()

                                    if self.input_mode == "ALPHA":
                                        self.active_spelled_word = True
                                    self.last_token_was_word = False
                                    self.last_added_label = stat_label
                                    self.stable_counter = 0
                                    self.spelling_lock = True
                                    self.post_static_tone_guard = TONE_GUARD_FRAMES
                                    self.last_static_time = now
                            else:
                                self.stable_label = stat_label
                                self.stable_counter = 1
                    else:
                        self.stable_counter = 0
                        if not is_recognized:
                            self.stable_label = ""
                            if majority_char:
                                shown = "Đ" if majority_char in ('DD', 'Đ') else majority_char
                                action_text = f"Đang nhận dạng: {shown} ({equiv_conf*100:.0f}%)..."
                else:
                    self.stable_counter = 0
                    self.stable_label = ""
                    if recording or speed >= 0.025:
                        self.prob_buf.clear()
                        self.vote_buf.clear()
                        if not recording and not tone_busy:
                            action_text = "Đang di chuyển tay..."
                    elif tone_busy:
                        self.prob_buf.clear()
                        self.vote_buf.clear()
                    elif self.awaiting_post_word_shift:
                        action_text = "Dịch chuyển tay hoặc hạ tay để nhập tiếp..."
                    elif wrist_y >= 0.85:
                        action_text = "Hãy nâng tay cao hơn một chút..."
                    elif self.freeze_static_timer > 0:
                        action_text = "Đang ổn định sau cử chỉ..."

                # =========================================================
                # TRẠNG THÁI VẼ DẤU — ƯU TIÊN CAO NHẤT, không bị tầng khác ghi đè
                # =========================================================
                if tone_state == ToneStrokeRecorder.DRAWING:
                    action_text = f"Đang vẽ dấu bằng ngón út ({len(self.tone_rec.path)} điểm) — dừng ngón út để chốt"
                    self.lbl_top3.configure(text="Đang ghi nét vẽ...")
                    progress_val = 0.0
                elif tone_state == ToneStrokeRecorder.ARMED:
                    action_text = "Sẵn sàng vẽ dấu: hãy vẽ dấu bằng ngón út..."
                    left = max(0.0, 1.0 - (now - self.tone_rec.armed_time) / ARM_WAIT_SEC)
                    progress_val = left
                elif tone_hold_pending and not tone_msg_now:
                    action_text = "Giữ yên ngón út để vẽ dấu..."
                    progress_val = min(self.tone_rec.hold / ARM_HOLD_FRAMES, 1.0)

            else:
                self.stable_counter = 0
                self.stable_label = ""
                self.last_added_label = ""
                self.last_added_dynamic = ""
                self.spelling_lock = False
                self.rearticulated_dip = False
                self.awaiting_post_word_shift = False
                self.post_word_anchor = None
                self.post_static_tone_guard = 0
                self.hand_enter_time = 0.0
                self.tracked_wrist = None
                self.recent_wrist_norm.clear()
                self.prob_buf.clear()
                self.vote_buf.clear()
                self.segmenter.reset()
                self.hand_counts_in_seg.clear()
                self.seg_raw_hands.clear()
                self._reset_tone_state()

                if self.hand_absent_start_time is None:
                    self.hand_absent_start_time = now

                absent_duration = now - self.hand_absent_start_time
                if absent_duration >= DROP_HAND_SPACE_DELAY and not self.space_inserted_on_drop:
                    self.current_text = self.txt_result.get("1.0", "end-1c")
                    if self.current_text and not self.current_text.endswith(" "):
                        self.current_text += " "
                        self.update_textbox()
                        action_text = "Đã tự động thêm [DẤU CÁCH]"
                    else:
                        action_text = "Đang chờ ký hiệu tiếp theo..."
                    self.active_spelled_word = False
                    self.last_token_was_word = False
                    self.space_inserted_on_drop = True
                elif self.space_inserted_on_drop:
                    action_text = "Đang chờ ký hiệu tiếp theo..."
                else:
                    action_text = f"Hạ tay nghỉ... ({absent_duration:.1f}s)"

            # Thông báo kết quả vẽ dấu tồn tại ngắn, chỉ khi không đang vẽ/chuẩn bị vẽ
            if (self.tone_rec.state == ToneStrokeRecorder.IDLE and self.result_msg[0]
                    and now < self.result_msg[1] and not self.segmenter.recording):
                if not action_text.startswith(("Đã", "Giữ yên", "Sẵn sàng")):
                    action_text = self.result_msg[0]

            self.lbl_action.configure(text=action_text)
            self.progress_bar.set(progress_val)

            # Vẽ chấm định vị đầu ngón út khi SẴN SÀNG (ARMED) để người dùng thấy ngay
            if hand is not None and self.tone_rec.state == ToneStrokeRecorder.ARMED:
                px_tip = int(hand.landmark[20].x * w)
                py_tip = int(hand.landmark[20].y * h)
                cv2.circle(frame, (px_tip, py_tip), 8, (0, 255, 255), -1, cv2.LINE_AA)

            # Vẽ vệt đường đi của ngón út lên video
            if len(self.trail) >= 2 and now < self.trail_until:
                pts_px = np.array(
                    [[int(px / aspect * w), int(py * h)] for px, py in self.trail], dtype=np.int32
                ).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts_px], False, (0, 229, 255), 4, cv2.LINE_AA)
                cv2.circle(frame, tuple(pts_px[-1][0]), 7, (0, 220, 0), -1, cv2.LINE_AA)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (710, 532))
            img_tk = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.cam_label.configure(image=img_tk)
            self.cam_label.image = img_tk

        self.after(15, self.update_video_frame)

    def on_closing(self):
        self.is_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    app = SignLanguageApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()