"""
Nhận diện ngôn ngữ ký hiệu tiếng Việt thời gian thực (QIPEDC 2020).
- Phân định chuẩn: H (3 ngón) vs V (2 ngón xòe) vs U (2 ngón khép).
- Cứu chữ Y khi bị mô hình nhầm với Số 6.
- Cân bằng độ nhạy tối ưu cho Ký hiệu động (Tôi, Tên là, Xin chào, Dấu thanh).
- Phím 'N' đổi chế độ Chữ <-> Số chuẩn xác 100%.
Chạy từ thư mục gốc: python test_realtime_vietnamese.py
"""
import os
import sys
import time
import math
import pickle
import warnings
from collections import deque
warnings.filterwarnings('ignore')

import cv2
import numpy as np

sys.path.append(os.path.abspath("."))
from src.preprocessing.normalizer import extract_and_normalize_landmarks
from src.preprocessing.dynamic_features import (
    landmarks_to_frame, MotionSegmenter, finalize_segment, classify_segment,
    START_THR, STOP_THR,
)
from src.utils.vietnamese_engine import apply_static_char, apply_mark_to_text, apply_word
from src.utils.helpers import (
    STATIC_MODEL_PATH, DYNAMIC_MODEL_PATH, DYNAMIC_SCALER_PATH,
    open_camera, create_hands, draw_texts, load_labels_config, refine_static_label, hv_debug,
    hv_features, fit_hv_classifier, reload_hv_model,
    mp_hands, mp_drawing,
)

# ---------------- CẤU HÌNH NGƯỠNG ĐÃ ĐƯỢC CÂN BẰNG CHUẨN ----------------
SMOOTH_WINDOW = 6
REQUIRED_STABLE = 6               # 6 frame (~0.2s) để xác nhận chữ tĩnh
FAST_STABLE = 3                   # Dấu mũ/móc/trăng và số ăn nhanh sau 3 frame
FAST_LABELS = ('DAU_MU', 'DAU_MOC', 'DAU_TRANG')

MIN_STATIC_CONF = 0.58            # Ngưỡng tĩnh thực tế (tránh bị quá cao làm mất chữ)
MIN_STATIC_MARGIN = 0.12

DYNAMIC_STOP_THR_NORMAL = 0.030
DYNAMIC_STOP_THR_RELAXED = 0.042
STATUS_HOLD = 35
FREEZE_AFTER_MARK = 18
MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG', 'CHAM', 'PHAY'}
DROP_HAND_SPACE_DELAY = 1.2
MAX_DYNAMIC_RECORD_FRAMES = 50

# NGƯỠNG ĐỘNG HỢP LÝ: Đảm bảo ăn cử chỉ đã train nhưng không ăn huơ tay rác
MIN_MARK_SPAN = 0.045             # Độ vung tay vừa phải cho dấu và từ ngữ
MIN_DYNAMIC_WORD_CONF = 0.60      # Từ động (TOI, XIN_CHAO, TEN_LA...) đạt >= 60%
MIN_DYNAMIC_MARK_CONF = 0.38      # Dấu thanh đạt >= 38%
MIN_MARGIN_OVER_REST = 0.18       # Vượt nhãn REST ít nhất 18%

# Danh mục từ động BẮT BUỘC dùng 2 tay (nếu từ nào làm 1 tay thì KHÔNG đưa vào đây)
TWO_HAND_GESTURES = {'TEN_LA', 'CAM_ON_2', 'XIN_CHAO_2', 'GIA_DINH', 'BAN_BE'}

# BẢNG ÁNH XẠ CHẾ ĐỘ CHỮ:
NUM_TO_ALPHA_MAP = {
    "SO_0": "O", "0": "O",
    "SO_1": "D", "1": "D",
    "SO_2": "V", "2": "V",
    "SO_3": "W", "3": "W",
    "SO_4": "B", "4": "B",
    "SO_6": "Y", "6": "Y",        # Cứu chữ Y nếu model đoán nhầm sang 6
}

# BẢNG ÁNH XẠ CHẾ ĐỘ SỐ:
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

# Gộp nhóm tương đồng để tính mass xác suất
CONFUSABLE_GROUPS = [
    {"U", "V", "H", "R", "SO_2"}, {"T", "P"}, {"D", "DD", "L", "SO_1"},
    {"M", "N"}, {"I", "Y", "SO_6", "6"}, {"C", "O", "SO_0"}, {"B", "SO_4"}, {"W", "SO_3"}
]


def group_of(label):
    key = str(label).strip().upper()
    for g in CONFUSABLE_GROUPS:
        if key in g:
            return g
    return {key}


def load_pickle(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"[Lỗi] Không nạp được {path}: {e}")
        return None


def dynamic_kind(label, dyn_cfg):
    kind = dyn_cfg.get(label, {}).get("type")
    if kind is None:
        kind = "mark" if label in MARK_LABELS else "word"
    return kind


def apply_dynamic(label, text, dyn_cfg):
    kind = dynamic_kind(label, dyn_cfg)
    if kind == "mark":
        return apply_mark_to_text(text, label)
    word = dyn_cfg.get(label, {}).get("text") or label.replace("_", " ")
    return apply_word(text, word)


def trace_span(trace, n):
    pts = list(trace)[-max(int(n), 2):]
    if len(pts) < 2:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def pct(x):
    try:
        return f"{float(x) * 100:.0f}%"
    except (TypeError, ValueError):
        return "-"


def main():
    static_model = load_pickle(STATIC_MODEL_PATH)
    if static_model is None:
        print(f"[Lỗi] Chưa có mô hình tĩnh: {STATIC_MODEL_PATH}")
        return
    classes = [str(c) for c in static_model.classes_]
    expected_dim = getattr(static_model, "n_features_in_", 63)

    dyn_model = load_pickle(DYNAMIC_MODEL_PATH)
    dyn_scaler = load_pickle(DYNAMIC_SCALER_PATH)
    has_dynamic = dyn_model is not None and dyn_scaler is not None

    cfg = load_labels_config()
    dyn_cfg = cfg.get("dynamic_labels", {})

    cap = open_camera()
    if cap is None:
        print("[Lỗi] Không thể mở Camera!")
        return

    window = "Nhan Dien Ngon Ngu Ky Hieu Tieng Viet"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    current_text = ""
    stable_label, stable_counter, last_added_label = "", 0, ""
    freeze_static_timer = 0
    status_msg, status_hold = "", 0
    show_debug = True
    fps, t_prev = 0.0, time.time()

    input_mode = "ALPHA"

    segmenter = MotionSegmenter()
    segmenter.start_thr = 0.040
    segmenter.stop_thr = 0.024
    start_thr = segmenter.start_thr

    prob_buf = deque(maxlen=SMOOTH_WINDOW)
    trace = deque(maxlen=200)
    hand_absent_start_time = None
    space_inserted_on_drop = False
    debug_info, dyn_debug = "", ""
    recording, speed = False, 0.0
    calib_label, calib_run, calib_i, calib_msg = None, 0, 0, ""
    no_start_timer = 0
    hv_samples = {"H": [], "V": []}

    try:
        with create_hands() as hands:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    cv2.waitKey(10)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                aspect = w / h
                now = time.time()
                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                
                num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
                hand = results.multi_hand_landmarks[0] if num_hands > 0 else None

                if freeze_static_timer > 0:
                    freeze_static_timer -= 1
                if no_start_timer > 0:
                    no_start_timer -= 1
                if status_hold > 0:
                    status_hold -= 1

                stat_label, stat_conf = None, 0.0
                is_recognized = False
                calibrating = calib_label is not None

                # ================= XỬ LÝ BÀN TAY =================
                if hand is not None:
                    hand_absent_start_time = None
                    space_inserted_on_drop = False

                    for hl in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                    
                    frame42 = landmarks_to_frame(hand, aspect)
                    trace.append((hand.landmark[9].x * aspect, hand.landmark[9].y))

                    # 1. KÝ HIỆU ĐỘNG (Dấu thanh + Từ ngữ)
                    can_start = has_dynamic and freeze_static_timer == 0 and not calibrating and no_start_timer == 0
                    finished = segmenter.update(frame42, allow_start=can_start)
                    recording = segmenter.recording
                    speed = segmenter.speed

                    if finished is None and recording and len(segmenter.seg) > MAX_DYNAMIC_RECORD_FRAMES:
                        finished = list(segmenter.seg)
                        segmenter.reset()
                        recording = False

                    # Hủy nét động nếu tay đứng yên
                    if finished is None and recording and len(segmenter.seg) >= 10:
                        if trace_span(trace, len(segmenter.seg)) < 0.030:
                            segmenter.reset()
                            recording = False
                            no_start_timer = 8

                    if recording or speed > start_thr:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                    # Kết thúc nét cử chỉ động -> Đánh giá phân loại
                    if finished is not None:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()
                        span = trace_span(trace, len(finished))
                        
                        vec_check = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        p_check = static_model.predict_proba([vec_check[:expected_dim]])[0]
                        max_static_p = float(np.max(p_check))
                        top_static_char = classes[int(np.argmax(p_check))]
                        is_settling_into_static = (max_static_p >= 0.65) and (top_static_char in ('DAU_MU', 'DAU_MOC', 'DAU_TRANG'))

                        if span >= MIN_MARK_SPAN and not is_settling_into_static:
                            seq = finalize_segment(finished)
                            if seq is not None:
                                label, conf, label2, conf2 = classify_segment(dyn_model, dyn_scaler, seq)
                                kind = dynamic_kind(label, dyn_cfg)
                                margin = conf - conf2
                                dyn_debug = f"Động: {label} {pct(conf)} | #2 {label2} {pct(conf2)}"

                                hand_count_valid = True
                                if label in TWO_HAND_GESTURES and num_hands < 2:
                                    hand_count_valid = False
                                    dyn_debug += " [Cần 2 tay]"

                                threshold = MIN_DYNAMIC_MARK_CONF if kind == "mark" else MIN_DYNAMIC_WORD_CONF
                                
                                is_valid = (
                                    label != "REST" 
                                    and kind != "rest" 
                                    and conf >= threshold 
                                    and margin >= MIN_MARGIN_OVER_REST 
                                    and hand_count_valid
                                )

                                if is_valid:
                                    current_text = apply_dynamic(label, current_text, dyn_cfg)
                                    name = dyn_cfg.get(label, {}).get("name", label)
                                    status_msg = f"Đã nhận: {name} ({pct(conf)})"
                                    freeze_static_timer = FREEZE_AFTER_MARK
                                    status_hold = STATUS_HOLD
                                else:
                                    status_msg = ""
                        else:
                            segmenter.reset()

                    # 2. KÝ HIỆU TĨNH
                    if not recording and finished is None and freeze_static_timer == 0 and not calibrating:
                        vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        proba = static_model.predict_proba([vec[:expected_dim]])[0]
                        prob_buf.append(np.asarray(proba, dtype=np.float64))
                        avg = np.mean(prob_buf, axis=0)

                        k1 = int(np.argmax(avg))
                        top_label = classes[k1]
                        raw_k = int(np.argmax(proba))
                        raw_label = classes[raw_k]
                        raw_conf = float(proba[raw_k])

                        # BƯỚC 1: Tính mass xác suất trên nhãn gốc
                        grp = group_of(top_label)
                        group_mass = float(sum(avg[i] for i, c in enumerate(classes) if c.strip().upper() in grp))
                        others = [float(avg[i]) for i, c in enumerate(classes) if c.strip().upper() not in grp]
                        margin = group_mass - (max(others) if others else 0.0)

                        stat_conf = group_mass
                        is_recognized = (group_mass >= MIN_STATIC_CONF) and (margin >= MIN_STATIC_MARGIN) and (len(prob_buf) >= 3)

                        # BƯỚC 2: Tinh chỉnh hình thái ngón (H 3 ngón, V 2 ngón, Y ngón út)
                        refined = refine_static_label(hand.landmark, top_label)

                        # BƯỚC 3: Ánh xạ chuẩn mực theo Mode
                        if input_mode == "ALPHA":
                            if refined in NUM_TO_ALPHA_MAP:
                                stat_label = NUM_TO_ALPHA_MAP[refined]
                            elif str(refined).startswith("SO_") or (str(refined).isdigit() and refined not in ('6',)):
                                is_recognized = False
                                stat_label = ""
                            else:
                                stat_label = refined
                        else:  # input_mode == "NUM"
                            if refined in ALPHA_TO_NUM_MAP:
                                stat_label = ALPHA_TO_NUM_MAP[refined]
                            elif str(refined).startswith("SO_"):
                                digit = refined.replace("SO_", "")
                                stat_label = digit if digit.isdigit() else ""
                                if not stat_label: is_recognized = False
                            elif str(refined).isdigit():
                                stat_label = str(refined)
                            else:
                                is_recognized = False
                                stat_label = ""

                        debug_info = f"Gốc:{raw_label}({raw_conf*100:.0f}%) -> {stat_label} ({stat_conf*100:.0f}%)"
                        if not is_recognized:
                            debug_info += " [CHƯA RÕ]"

                        is_fast = (input_mode == "NUM") or (stat_label in FAST_LABELS) or str(top_label).startswith("SO_")
                        target_stable = FAST_STABLE if is_fast else REQUIRED_STABLE
                        stop_thr = DYNAMIC_STOP_THR_RELAXED if is_fast else DYNAMIC_STOP_THR_NORMAL
                        holding = speed < stop_thr

                        if holding and is_recognized and stat_label and str(stat_label).upper() != "SPACE":
                            if stat_label == stable_label:
                                stable_counter += 1
                                if stable_counter >= target_stable and stat_label != last_added_label:
                                    current_text = apply_static_char(current_text, stat_label, mode=input_mode)
                                    last_added_label = stat_label
                            else:
                                stable_label, stable_counter = stat_label, 1
                        else:
                            stable_counter = 0
                            if not is_recognized:
                                stable_label = ""
                    elif freeze_static_timer > 0 or calibrating:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                else:
                    recording = False
                    speed = 0.0
                    stable_label, stable_counter, last_added_label = "", 0, ""
                    freeze_static_timer = 0
                    debug_info = ""
                    prob_buf.clear()
                    trace.clear()
                    segmenter.reset()

                    if hand_absent_start_time is None:
                        hand_absent_start_time = now

                    absent_duration = now - hand_absent_start_time
                    if absent_duration >= DROP_HAND_SPACE_DELAY and not space_inserted_on_drop:
                        if current_text and not current_text.endswith(" "):
                            current_text += " "
                            status_msg = "Tự động thêm [DẤU CÁCH]"
                            status_hold = STATUS_HOLD
                        space_inserted_on_drop = True

                # ================= GIAO DIỆN HIỂN THỊ =================
                if hand is None:
                    if space_inserted_on_drop:
                        action = "Đang chờ ký hiệu tiếp theo..."
                    else:
                        elapsed = now - (hand_absent_start_time or now)
                        action = f"Hạ tay nghỉ... ({elapsed:.1f}s)"
                elif calibrating:
                    action = f"HIỆU CHUẨN {calib_label}: {calib_run}/{HV_RUN_SAMPLES}"
                elif recording:
                    action = f"ĐANG GHI NHẬN CỬ CHỈ... ({len(segmenter.seg)} frame)"
                elif status_hold > 0:
                    action = status_msg
                elif freeze_static_timer > 0:
                    action = "Đang chờ ký hiệu tiếp theo..."
                elif is_recognized and stat_label and str(stat_label).upper() != "SPACE":
                    shown = "Đ" if stat_label in ('DD', 'Đ') else stat_label
                    action = f"Đang giữ: {shown} ({stat_conf * 100:.0f}%)"
                else:
                    action = "Cử chỉ chưa rõ / Huơ tay tự do (?)"

                # Thanh tiến trình
                cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
                if stable_counter > 0 and is_recognized and freeze_static_timer == 0:
                    is_fast = (input_mode == "NUM") or (stable_label in FAST_LABELS) or str(top_label).startswith("SO_")
                    cur_target = FAST_STABLE if is_fast else REQUIRED_STABLE
                    prog = int((w - 40) * min(stable_counter, cur_target) / cur_target)
                    cv2.rectangle(frame, (20, 54), (20 + prog, 60), (0, 255, 0), -1)

                cv2.rectangle(frame, (0, h - 85), (w, h), (20, 20, 20), -1)

                shown_text = current_text if current_text else "[Chưa có nội dung]"
                if len(shown_text) > 40:
                    shown_text = "…" + shown_text[-39:]

                mode_label = "[CHẾ ĐỘ: SỐ]" if input_mode == "NUM" else "[CHẾ ĐỘ: CHỮ]"
                mode_color = (0, 165, 255) if input_mode == "NUM" else (0, 255, 0)

                items = [
                    (action, (20, 14), (0, 255, 255) if is_recognized else (180, 180, 180), 24),
                    (f"{mode_label} (Bấm N để đổi)", (w - 270, 40), mode_color, 16),
                    ("KẾT QUẢ:", (20, h - 78), (180, 180, 180), 18),
                    (shown_text, (20, h - 52), (0, 255, 0), 30),
                ]
                if show_debug:
                    freeze_text = f" | Khóa={freeze_static_timer}" if freeze_static_timer > 0 else ""
                    items.append((
                        f"v={speed:.3f} | Tay={num_hands} | FPS={fps:.0f}"
                        f"{' [REC]' if recording else ''}{freeze_text}",
                        (20, 72), (200, 200, 200), 16))
                    if debug_info:
                        items.append((debug_info, (20, 95), (0, 255, 255) if is_recognized else (100, 100, 255), 16))
                    if dyn_debug:
                        items.append((dyn_debug, (20, 118), (255, 200, 0), 16))
                frame = draw_texts(frame, items)

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == 8:
                    current_text = current_text[:-1]
                    last_added_label = ""
                elif key == ord(' '):
                    current_text += " "
                    last_added_label = ""
                elif key in (ord('c'), ord('C')):
                    current_text = ""
                    last_added_label = ""
                elif key in (ord('d'), ord('D')):
                    show_debug = not show_debug
                elif key in (ord('n'), ord('N')):
                    input_mode = "NUM" if input_mode == "ALPHA" else "ALPHA"
                    status_msg = f"Đã chuyển sang: {'[SỐ ĐẾM]' if input_mode == 'NUM' else '[CHỮ CÁI]'}"
                    status_hold = STATUS_HOLD
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()