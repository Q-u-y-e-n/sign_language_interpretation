"""
Nhận diện ngôn ngữ ký hiệu tiếng Việt theo thời gian thực (QIPEDC 2020).
- Khắc phục hoàn toàn việc nhầm lẫn U vs V vs H vs R.
- Khắc phục lỗi nhảy từ động (như TEN_LA) khi làm chữ tĩnh hoặc Dấu Mũ (DAU_MU)[cite: 6].
- Ràng buộc số lượng tay: Các từ động 2 tay chỉ kích hoạt khi đủ 2 bàn tay trên camera.
- Ghép câu tự nhiên: Từ động + Chữ cái tĩnh đánh vần tên riêng.
Chạy: python test_realtime_vietnamese.py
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

# ---------------- Cấu hình phân loại & lọc nhiễu ----------------
SMOOTH_WINDOW = 6
REQUIRED_STABLE = 6
FAST_STABLE = 3                   # M, N, dấu mũ, móc, trăng ăn nhanh sau 3 frame
FAST_LABELS = ('M', 'N', 'DAU_MU', 'DAU_MOC', 'DAU_TRANG')
MIN_CONF = 0.50
MIN_MARGIN = 0.10
DYNAMIC_STOP_THR_NORMAL = 0.030
DYNAMIC_STOP_THR_RELAXED = 0.045
STATUS_HOLD = 35
FREEZE_AFTER_MARK = 18            # Khóa tĩnh sau khi ăn dấu/từ động để tránh chữ rác[cite: 2]
MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG', 'CHAM', 'PHAY'}
DROP_HAND_SPACE_DELAY = 1.2
MAX_DYNAMIC_RECORD_FRAMES = 50
MIN_MARK_SPAN = 0.045
JITTER_ABORT_FRAMES = 10
JITTER_ABORT_SPAN = 0.03
NO_START_FRAMES = 8
HV_RUN_SAMPLES = 300
HV_SAMPLE_EVERY = 2
HV_MIN_SAMPLES = 150

# Ngưỡng chặt chẽ cho Ký hiệu động
MIN_DYNAMIC_WORD_CONF = 0.75      # Từ động (TEN_LA, TOI...) phải chắc chắn >= 75%
MIN_DYNAMIC_MARK_CONF = 0.40      # Dấu thanh (SAC, HUYEN...) cần >= 40%
MIN_MARGIN_OVER_REST = 0.25       # Phải vượt nhãn đứng thứ 2 ít nhất 25%

# Danh mục các từ động bắt buộc phải thực hiện bằng 2 TAY
TWO_HAND_GESTURES = {'TEN_LA', 'CAM_ON_2', 'XIN_CHAO_2', 'GIA_DINH', 'BAN_BE', 'DONG_Y_2'}

# Gộp U, V, H, R chung nhóm để hình học phân loại chuẩn xác
CONFUSABLE_GROUPS = [
    {"U", "V", "H", "R"}, {"T", "P"}, {"D", "DD", "L"},
    {"M", "N"}, {"I", "Y"}, {"C", "O"},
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
    
    # Ghép từ động chuẩn ngữ pháp kèm khoảng trắng phân cách
    word = dyn_cfg.get(label, {}).get("text") or label.replace("_", " ")
    text = text.strip()
    if text:
        return f"{text} {word} "
    return f"{word} "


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
    settings = cfg.get("dynamic_settings", {})
    min_conf = float(settings.get("min_confidence", 0.35))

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

    segmenter = MotionSegmenter()
    if hasattr(segmenter, "start_thr"):
        segmenter.start_thr = 0.040
    if hasattr(segmenter, "stop_thr"):
        segmenter.stop_thr = 0.024
    start_thr = getattr(segmenter, "start_thr", START_THR)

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
                calibrating = calib_label is not None

                # ================= XỬ LÝ BÀN TAY =================
                if hand is not None:
                    hand_absent_start_time = None
                    space_inserted_on_drop = False

                    # Vẽ landmarks cho tất cả các tay xuất hiện
                    for hl in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                    
                    frame42 = landmarks_to_frame(hand, aspect)
                    trace.append((hand.landmark[9].x * aspect, hand.landmark[9].y))

                    # Hiệu chuẩn H/V trực tiếp
                    if calibrating:
                        calib_i += 1
                        if calib_i % HV_SAMPLE_EVERY == 0:
                            hv_samples[calib_label].append(hv_features(hand.landmark))
                            calib_run += 1
                            if calib_run >= HV_RUN_SAMPLES:
                                calib_msg = f"Đủ lượt {calib_label}. Bấm 1/2 thu tiếp, 3 để lưu"
                                calib_label, calibrating = None, False

                    # 1. KÝ HIỆU ĐỘNG (Dấu thanh + Từ ngữ)
                    can_start = has_dynamic and freeze_static_timer == 0 and not calibrating and no_start_timer == 0
                    finished = segmenter.update(frame42, allow_start=can_start)
                    recording = segmenter.recording
                    speed = segmenter.speed

                    if finished is None and recording and len(segmenter.seg) > MAX_DYNAMIC_RECORD_FRAMES:
                        finished = list(segmenter.seg)
                        segmenter.reset()
                        recording = False

                    # Hủy nét động nếu tay gần như đứng yên (tư thế tĩnh)
                    if finished is None and recording and len(segmenter.seg) >= JITTER_ABORT_FRAMES:
                        if trace_span(trace, len(segmenter.seg)) < JITTER_ABORT_SPAN:
                            segmenter.reset()
                            recording = False
                            no_start_timer = NO_START_FRAMES
                            dyn_debug = "Hủy nét: tay đứng yên (tư thế tĩnh)"

                    if recording or speed > start_thr:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                    # Xử lý khi kết thúc nét chuyển động
                    if finished is not None:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()
                        span = trace_span(trace, len(finished))
                        
                        # KIỂM TRA HÌNH THÁI TĨNH TẠI ĐIỂM DỪNG:
                        # Nếu điểm dừng là dấu mũ hoặc chữ cái rõ rệt -> Chỉ là động tác đưa tay vào vị trí[cite: 6]
                        vec_check = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        p_check = static_model.predict_proba([vec_check[:expected_dim]])[0]
                        max_static_p = float(np.max(p_check))
                        top_static_char = classes[int(np.argmax(p_check))]
                        
                        is_settling_into_static = (max_static_p >= 0.55) and (top_static_char in ('DAU_MU', 'DAU_MOC', 'DAU_TRANG'))

                        if span >= MIN_MARK_SPAN and not is_settling_into_static:
                            seq = finalize_segment(finished)
                            if seq is not None:
                                label, conf, label2, conf2 = classify_segment(dyn_model, dyn_scaler, seq)
                                kind = dynamic_kind(label, dyn_cfg)
                                margin = conf - conf2
                                dyn_debug = f"Động: {label} {pct(conf)} | #2 {label2} {pct(conf2)}"

                                # RÀNG BUỘC SỐ LƯỢNG TAY: Từ động 2 tay bắt buộc phải có đủ 2 tay
                                hand_count_valid = True
                                if label in TWO_HAND_GESTURES and num_hands < 2:
                                    hand_count_valid = False
                                    dyn_debug += " [Bỏ qua: Cần 2 tay]"

                                # Kiểm tra ngưỡng phân loại và hiệu số an toàn với REST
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

                    # 2. KÝ HIỆU TĨNH (Chạy khi không vẽ động và không trong thời gian đóng băng)
                    if not recording and finished is None and freeze_static_timer == 0 and not calibrating:
                        vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        proba = static_model.predict_proba([vec[:expected_dim]])[0]
                        prob_buf.append(np.asarray(proba, dtype=np.float64))
                        avg = np.mean(prob_buf, axis=0)

                        k1 = int(np.argmax(avg))
                        top_label = classes[k1]
                        grp = group_of(top_label)

                        group_mass = float(sum(avg[i] for i, c in enumerate(classes)
                                               if c.strip().upper() in grp))
                        others = [float(avg[i]) for i, c in enumerate(classes)
                                  if c.strip().upper() not in grp]
                        p2 = max(others) if others else 0.0
                        margin = group_mass - p2

                        stat_label = refine_static_label(hand.landmark, top_label)
                        stat_conf = group_mass
                        reliable = (group_mass >= MIN_CONF) and (margin >= MIN_MARGIN) and (len(prob_buf) >= 3)
                        raw_k = int(np.argmax(proba))
                        debug_info = (f"Gốc:{classes[raw_k]}({proba[raw_k] * 100:.0f}%) | TB:{top_label} "
                                      f"-> {stat_label} | nhóm={group_mass * 100:.0f}%")

                        if top_label.upper() in ("H", "V", "U", "R"):
                            debug_info += " | " + hv_debug(hand.landmark)

                        target_stable = FAST_STABLE if stat_label in FAST_LABELS else REQUIRED_STABLE
                        stop_thr = DYNAMIC_STOP_THR_RELAXED if stat_label in ('M', 'N', 'DAU_MU', 'DAU_MOC', 'DAU_TRANG') else DYNAMIC_STOP_THR_NORMAL
                        holding = speed < stop_thr

                        if holding and reliable and str(stat_label).upper() != "SPACE":
                            if stat_label == stable_label:
                                stable_counter += 1
                                if stable_counter >= target_stable and stat_label != last_added_label:
                                    current_text = apply_static_char(current_text, stat_label)
                                    last_added_label = stat_label
                            else:
                                stable_label, stable_counter = stat_label, 1
                        else:
                            stable_counter = 0
                            if not reliable:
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
                    action = f"ĐANG NHẬN DIỆN CỬ CHỈ... ({len(segmenter.seg)} frame)"
                elif status_hold > 0:
                    action = status_msg
                elif freeze_static_timer > 0:
                    action = "Đang chờ ký hiệu tiếp theo..."
                elif stat_label and str(stat_label).upper() != "SPACE":
                    shown = "Đ" if stat_label in ('DD', 'Đ') else stat_label
                    action = f"Đang giữ: {shown} ({stat_conf * 100:.0f}%)"
                else:
                    action = f"Đang chờ ({num_hands} tay)..."

                # Thanh tiến trình tích lũy chữ tĩnh
                cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
                if stable_counter > 0 and freeze_static_timer == 0:
                    cur_target = FAST_STABLE if stable_label in FAST_LABELS else REQUIRED_STABLE
                    prog = int((w - 40) * min(stable_counter, cur_target) / cur_target)
                    cv2.rectangle(frame, (20, 54), (20 + prog, 60), (0, 255, 0), -1)

                # Khung kết quả văn bản
                cv2.rectangle(frame, (0, h - 85), (w, h), (20, 20, 20), -1)

                shown_text = current_text if current_text else "[Chưa có nội dung]"
                if len(shown_text) > 40:
                    shown_text = "…" + shown_text[-39:]
                items = [
                    (action, (20, 14), (0, 255, 255) if not recording else (0, 255, 0), 26),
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
                        items.append((debug_info, (20, 95), (0, 255, 255), 16))
                    if dyn_debug:
                        items.append((dyn_debug, (20, 118), (255, 200, 0), 16))
                    items.append((
                        f"HV mau: H={len(hv_samples['H'])} V={len(hv_samples['V'])} "
                        f"(1=thu H, 2=thu V, 3=luu, 0=xoa) {calib_msg}",
                        (20, 141), (180, 255, 180), 16))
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
                elif key == ord('1'):
                    calib_label, calib_run, calib_i = "H", 0, 0
                    calib_msg = "Đang thu mẫu H..."
                elif key == ord('2'):
                    calib_label, calib_run, calib_i = "V", 0, 0
                    calib_msg = "Đang thu mẫu V..."
                elif key == ord('0'):
                    calib_label = None
                    hv_samples = {"H": [], "V": []}
                    calib_msg = "Đã xoá mẫu H/V"
                elif key == ord('3'):
                    nh, nv = len(hv_samples['H']), len(hv_samples['V'])
                    if min(nh, nv) < HV_MIN_SAMPLES:
                        calib_msg = f"Chưa đủ mẫu (cần ≥{HV_MIN_SAMPLES} mỗi nhãn)"
                    else:
                        calib_label = None
                        ok, info = fit_hv_classifier(hv_samples['H'], hv_samples['V'])
                        if ok:
                            reload_hv_model()
                            calib_msg = f"Đã lưu. Chính xác kiểm chứng {info * 100:.1f}%"
                            print(f"[HV] {calib_msg}")
                        else:
                            calib_msg = f"Lỗi: {info}"
                            print(f"[HV] {calib_msg}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()