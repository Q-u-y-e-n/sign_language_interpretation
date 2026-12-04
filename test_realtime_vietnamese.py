"""
Nhận diện ngôn ngữ ký hiệu tiếng Việt thời gian thực (QIPEDC 2020).
- Tích hợp phân tích biểu đồ đường di chuyển (Trajectory Geometry) của cổ tay và đầu ngón trỏ.
- Hỗ trợ đầy đủ 28 nhãn động vừa huấn luyện (XIN_LOI 2 tay, BAY_GIO, HANH_PHUC, TAM_BIET...).
- Vẽ trực quan biểu đồ đường di chuyển của đầu ngón trỏ và cổ tay trên màn hình.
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
    landmarks_to_frame, MotionSegmenter, finalize_segment,
    analyze_trajectory, classify_segment_with_trajectory,
    START_THR, STOP_THR,
)
from src.utils.vietnamese_engine import apply_static_char, apply_mark_to_text, apply_word
from src.utils.helpers import (
    STATIC_MODEL_PATH, DYNAMIC_MODEL_PATH, DYNAMIC_SCALER_PATH,
    open_camera, create_hands, draw_texts, load_labels_config, refine_static_label,
    mp_hands, mp_drawing,
)

# ---------------- CẤU HÌNH HỆ THỐNG ----------------
SMOOTH_WINDOW = 6
REQUIRED_STABLE = 7
FAST_STABLE = 3
FAST_LABELS = ('DAU_MU', 'DAU_MOC', 'DAU_TRANG')

MIN_STATIC_CONF = 0.58
MIN_STATIC_MARGIN = 0.12

DYNAMIC_STOP_THR_NORMAL = 0.024
DYNAMIC_STOP_THR_RELAXED = 0.038
STATUS_HOLD = 35
FREEZE_AFTER_MARK = 18
MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG'}
DROP_HAND_SPACE_DELAY = 1.2
MAX_DYNAMIC_RECORD_FRAMES = 55

# NGƯỠNG ĐỘNG
MIN_DYNAMIC_WORD_CONF = 0.36
MIN_DYNAMIC_MARK_CONF = 0.35
MIN_MARGIN_OVER_REST = 0.05

# DANH MỤC CỬ CHỈ 2 TAY CHUẨN (BAO GỒM XIN_LOI VÀ CÁC TỪ MỚI 2 TAY)
TWO_HAND_GESTURES = {
    'XIN_CHAO', 'XIN_LOI', 'VUI', 'LAI', 'TUOI', 'CAM_ON', 'TEN_LA', 'GAP',
    'BAY_GIO', 'HANH_PHUC', 'THOAI_MAI', 'HEN', 'TEN_KY_HIEU'
}

# DANH MỤC CỬ CHỈ TỪ ĐỘNG 1 TAY
ONE_HAND_WORDS = {
    'BAO_NHIEU', 'BAN', 'TOI_1',
    'BUON', 'CAM_THAY', 'GI', 'KHO_CHIU', 'TAM_BIET', 'THAT_VONG'
}

NUM_TO_ALPHA_MAP = {
    "SO_0": "O", "0": "O", "SO_1": "D", "1": "D", "SO_2": "V", "2": "V",
    "SO_3": "W", "3": "W", "SO_4": "B", "4": "B", "SO_6": "Y", "6": "Y",
}

ALPHA_TO_NUM_MAP = {
    "O": "0", "SO_0": "0", "0": "0", "D": "1", "SO_1": "1", "1": "1",
    "V": "2", "SO_2": "2", "2": "2", "W": "3", "SO_3": "3", "3": "3",
    "B": "4", "SO_4": "4", "4": "4", "SO_5": "5", "5": "5",
    "SO_6": "6", "6": "6", "Y": "6", "SO_7": "7", "7": "7",
    "SO_8": "8", "8": "8", "SO_9": "9", "9": "9",
}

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


def pct(x):
    try:
        return f"{float(x) * 100:.0f}%"
    except (TypeError, ValueError):
        return "-"


def select_consistent_hand(hands_list, prev_wrist, aspect):
    if not hands_list:
        return None, None
    if prev_wrist is None or len(hands_list) == 1:
        chosen = hands_list[0]
        wrist = (chosen.landmark[0].x * aspect, chosen.landmark[0].y)
        return chosen, wrist

    best_hand = hands_list[0]
    min_dist = float('inf')
    for h in hands_list:
        w = (h.landmark[0].x * aspect, h.landmark[0].y)
        d = math.hypot(w[0] - prev_wrist[0], w[1] - prev_wrist[1])
        if d < min_dist:
            min_dist = d
            best_hand = h

    chosen_wrist = (best_hand.landmark[0].x * aspect, best_hand.landmark[0].y)
    return best_hand, chosen_wrist


def draw_trajectory_overlay(frame, idx_pts, wrist_pts):
    """Vẽ biểu đồ đường di chuyển của đầu ngón trỏ (xanh lá) và cổ tay (cam) lên khung hình."""
    if len(idx_pts) >= 2:
        pts_i = np.array(idx_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_i], isClosed=False, color=(0, 255, 120), thickness=2)
        cv2.circle(frame, tuple(pts_i[-1][0]), 5, (0, 255, 255), -1)
    if len(wrist_pts) >= 2:
        pts_w = np.array(wrist_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_w], isClosed=False, color=(0, 165, 255), thickness=2)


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
    last_added_dynamic = ""
    freeze_static_timer = 0
    status_msg, status_hold = "", 0
    show_debug = True
    fps, t_prev = 0.0, time.time()

    input_mode = "ALPHA"

    segmenter = MotionSegmenter()
    segmenter.start_thr = 0.032
    segmenter.stop_thr = 0.020

    prob_buf = deque(maxlen=SMOOTH_WINDOW)
    idx_draw_trace = deque(maxlen=35)
    wrist_draw_trace = deque(maxlen=35)
    tracked_wrist = None
    hand_absent_start_time = None
    space_inserted_on_drop = False
    debug_info, dyn_debug, traj_debug = "", "", ""
    recording, speed = False, 0.0
    no_start_timer = 0

    hand_counts_in_seg = []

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
                hand, tracked_wrist = select_consistent_hand(results.multi_hand_landmarks, tracked_wrist, aspect)

                if freeze_static_timer > 0:
                    freeze_static_timer -= 1
                if no_start_timer > 0:
                    no_start_timer -= 1
                if status_hold > 0:
                    status_hold -= 1

                stat_label, stat_conf = None, 0.0
                is_recognized = False

                if hand is not None:
                    hand_absent_start_time = None
                    space_inserted_on_drop = False

                    for hl in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

                    # Lưu điểm vẽ biểu đồ đường di chuyển (pixel)
                    idx_px = (int(hand.landmark[8].x * w), int(hand.landmark[8].y * h))
                    wrist_px = (int(hand.landmark[0].x * w), int(hand.landmark[0].y * h))
                    idx_draw_trace.append(idx_px)
                    wrist_draw_trace.append(wrist_px)

                    frame42 = landmarks_to_frame(hand, aspect)

                    # 1. KÝ HIỆU ĐỘNG (KHÓA KHI ĐANG GIỮ CHỮ TĨNH)
                    can_start = (
                        has_dynamic
                        and freeze_static_timer == 0
                        and no_start_timer == 0
                        and stable_counter < 2
                    )
                    finished = segmenter.update(frame42, allow_start=can_start)
                    recording = segmenter.recording
                    speed = segmenter.speed

                    if recording:
                        hand_counts_in_seg.append(num_hands)
                    else:
                        if finished is None:
                            hand_counts_in_seg.clear()

                    if finished is None and recording and len(segmenter.seg) > MAX_DYNAMIC_RECORD_FRAMES:
                        finished = list(segmenter.seg)
                        segmenter.reset()
                        recording = False

                    if recording or speed > segmenter.start_thr:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                    # Kết thúc cử chỉ động -> Phân tích biểu đồ đường đi & phân loại
                    if finished is not None:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                        had_two_hands = sum(1 for c in hand_counts_in_seg if c >= 2) >= 2 or num_hands >= 2
                        hand_counts_in_seg.clear()

                        # Chống chen động vào tĩnh
                        is_static_settled = False
                        if not had_two_hands and num_hands == 1:
                            vec_check = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                            p_check = static_model.predict_proba([vec_check[:expected_dim]])[0]
                            max_static_p = float(np.max(p_check))
                            top_static_char = classes[int(np.argmax(p_check))]
                            is_static_settled = (max_static_p >= 0.60) and (top_static_char != "SPACE")

                        if not is_static_settled:
                            seq = finalize_segment(finished)
                            traj = analyze_trajectory(finished)
                            if seq is not None:
                                label, conf, label2, conf2 = classify_segment_with_trajectory(
                                    dyn_model, dyn_scaler, seq, traj,
                                    had_two_hands=had_two_hands,
                                    allowed_two_hand=TWO_HAND_GESTURES,
                                    allowed_one_hand=ONE_HAND_WORDS,
                                    mark_labels=MARK_LABELS,
                                )
                                kind = dynamic_kind(label, dyn_cfg)
                                margin = conf - conf2
                                dyn_debug = f"Động: {label} {pct(conf)} | #2 {label2} {pct(conf2)}"
                                if traj is not None:
                                    traj_debug = (
                                        f"Quỹ đạo: thẳng={traj['i_straight']:.2f} | "
                                        f"dx={traj['i_dx']:+.2f}, dy={traj['i_dy']:+.2f} | "
                                        f"đổi chiều=({traj['flips_x']},{traj['flips_y']})"
                                    )

                                is_valid = False

                                if had_two_hands:
                                    if label == "REST" and label2 in TWO_HAND_GESTURES and conf2 >= 0.25:
                                        label, conf = label2, conf2
                                    if label in TWO_HAND_GESTURES and conf >= MIN_DYNAMIC_WORD_CONF:
                                        if label != last_added_dynamic or freeze_static_timer == 0:
                                            is_valid = True
                                    else:
                                        dyn_debug += " [Chưa rõ cử chỉ 2 tay]"
                                else:
                                    if label in TWO_HAND_GESTURES:
                                        is_valid = False
                                        dyn_debug += " [Chỉ có 1 tay]"
                                    elif kind == "mark":
                                        if conf >= MIN_DYNAMIC_MARK_CONF and label != "REST":
                                            is_valid = True
                                    elif label in ONE_HAND_WORDS:
                                        if label == "TOI_1" and hand.landmark[0].y < 0.45:
                                            is_valid = False
                                            dyn_debug += " [Tôi ở vùng ngực]"
                                        elif label == "BUON" and conf < 0.65:
                                            is_valid = False
                                            dyn_debug += " [Loại: BUON < 65%]"
                                        elif conf >= 0.45 and margin >= MIN_MARGIN_OVER_REST:
                                            is_valid = True

                                if is_valid:
                                    current_text = apply_dynamic(label, current_text, dyn_cfg)
                                    name = dyn_cfg.get(label, {}).get("name", label)
                                    status_msg = f"Đã nhận: {name} ({pct(conf)})"
                                    last_added_dynamic = label
                                    freeze_static_timer = FREEZE_AFTER_MARK
                                    status_hold = STATUS_HOLD
                                else:
                                    status_msg = ""
                        else:
                            segmenter.reset()

                    # 2. KÝ HIỆU TĨNH (CHỈ KHI ĐỨNG YÊN VÀ DÙNG 1 TAY)
                    if not recording and finished is None and freeze_static_timer == 0 and num_hands == 1:
                        vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        proba = static_model.predict_proba([vec[:expected_dim]])[0]
                        prob_buf.append(np.asarray(proba, dtype=np.float64))
                        avg = np.mean(prob_buf, axis=0)

                        k1 = int(np.argmax(avg))
                        top_label = classes[k1]
                        raw_k = int(np.argmax(proba))
                        raw_label = classes[raw_k]
                        raw_conf = float(proba[raw_k])

                        grp = group_of(top_label)
                        group_mass = float(sum(avg[i] for i, c in enumerate(classes) if c.strip().upper() in grp))
                        others = [float(avg[i]) for i, c in enumerate(classes) if c.strip().upper() not in grp]
                        margin = group_mass - (max(others) if others else 0.0)

                        stat_conf = group_mass
                        is_recognized = (group_mass >= MIN_STATIC_CONF) and (margin >= MIN_STATIC_MARGIN) and (len(prob_buf) >= 3)

                        refined = refine_static_label(hand.landmark, top_label)

                        if input_mode == "ALPHA":
                            if refined in NUM_TO_ALPHA_MAP:
                                stat_label = NUM_TO_ALPHA_MAP[refined]
                            elif str(refined).startswith("SO_") or (str(refined).isdigit() and refined not in ('6',)):
                                is_recognized = False
                                stat_label = ""
                            else:
                                stat_label = refined
                        else:
                            if refined in ALPHA_TO_NUM_MAP:
                                stat_label = ALPHA_TO_NUM_MAP[refined]
                            elif str(refined).startswith("SO_"):
                                digit = refined.replace("SO_", "")
                                stat_label = digit if digit.isdigit() else ""
                                if not stat_label:
                                    is_recognized = False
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
                    elif freeze_static_timer > 0:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                else:
                    recording = False
                    speed = 0.0
                    tracked_wrist = None
                    stable_label, stable_counter, last_added_label = "", 0, ""
                    last_added_dynamic = ""
                    freeze_static_timer = 0
                    debug_info = ""
                    prob_buf.clear()
                    idx_draw_trace.clear()
                    wrist_draw_trace.clear()
                    segmenter.reset()
                    hand_counts_in_seg.clear()

                    if hand_absent_start_time is None:
                        hand_absent_start_time = now

                    absent_duration = now - hand_absent_start_time
                    if absent_duration >= DROP_HAND_SPACE_DELAY and not space_inserted_on_drop:
                        if current_text and not current_text.endswith(" "):
                            current_text += " "
                            status_msg = "Tự động thêm [DẤU CÁCH]"
                            status_hold = STATUS_HOLD
                        space_inserted_on_drop = True

                # Vẽ biểu đồ đường di chuyển khi debug bật
                if show_debug and hand is not None:
                    draw_trajectory_overlay(frame, idx_draw_trace, wrist_draw_trace)

                # ================= GIAO DIỆN HIỂN THỊ =================
                if hand is None:
                    if space_inserted_on_drop:
                        action = "Đang chờ ký hiệu tiếp theo..."
                    else:
                        elapsed = now - (hand_absent_start_time or now)
                        action = f"Hạ tay nghỉ... ({elapsed:.1f}s)"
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
                    action = f"Đang chờ ({num_hands} tay)..."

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
                    if traj_debug:
                        items.append((traj_debug, (20, 141), (120, 255, 180), 15))
                frame = draw_texts(frame, items)

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == 8:
                    current_text = current_text[:-1]
                    last_added_label = ""
                    last_added_dynamic = ""
                elif key == ord(' '):
                    current_text += " "
                    last_added_label = ""
                    last_added_dynamic = ""
                elif key in (ord('c'), ord('C')):
                    current_text = ""
                    last_added_label = ""
                    last_added_dynamic = ""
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