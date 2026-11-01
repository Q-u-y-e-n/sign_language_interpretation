"""
Nhận diện ngôn ngữ ký hiệu tiếng Việt theo thời gian thực (QIPEDC 2020).
Khớp với helpers.py hiện tại: chỉ dùng refine_static_label(landmarks, model_label).

Cách phối hợp mô hình và hình học:
  - Làm mượt xác suất Random Forest qua nhiều frame.
  - Độ tin cậy = tổng xác suất của "nhóm dễ nhầm" chứa nhãn đứng đầu (U/R, H/V, T/P, D/DD/L, M/N, I/Y, C/O).
    Trong cùng nhóm, hình học của refine_static_label quyết định chữ cuối cùng.
  - Dấu động: không chặn bắt đầu nét khi đang giữ chữ tĩnh; span đo từ vị trí bàn tay thật.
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

# ---------------- Cấu hình ----------------
SMOOTH_WINDOW = 6
REQUIRED_STABLE = 6
FAST_STABLE = 3                   # M, N, dấu mũ, móc, trăng
FAST_LABELS = ('M', 'N', 'DAU_MU', 'DAU_MOC', 'DAU_TRANG')
MIN_CONF = 0.55                   # tổng xác suất của nhóm nhãn đứng đầu
MIN_MARGIN = 0.12                 # nhóm đứng đầu hơn nhãn khác nhóm ít nhất ngần này
DYNAMIC_STOP_THR_NORMAL = 0.030
DYNAMIC_STOP_THR_RELAXED = 0.042
STATUS_HOLD = 35
FREEZE_AFTER_MARK = 16
MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG', 'CHAM', 'PHAY'}
DROP_HAND_SPACE_DELAY = 1.2
MAX_DYNAMIC_RECORD_FRAMES = 60
MIN_MARK_SPAN = 0.05              # theo đơn vị chiều cao ảnh (0..1)
JITTER_ABORT_FRAMES = 10          # ghi ≥ ngần này frame mà tay gần như đứng yên thì huỷ nét
JITTER_ABORT_SPAN = 0.03          # span (chiều cao ảnh) dưới mức này = tư thế tĩnh, không phải nét vẽ
NO_START_FRAMES = 8               # sau khi huỷ, chưa cho bắt đầu nét mới ngay
HV_RUN_SAMPLES = 300              # số mẫu mỗi lượt hiệu chuẩn H/V
HV_SAMPLE_EVERY = 2               # lấy 1 mẫu mỗi N frame
HV_MIN_SAMPLES = 150              # tối thiểu mỗi nhãn để huấn luyện

# Các nhãn mà refine_static_label được phép phân định lại với nhau
CONFUSABLE_GROUPS = [
    {"U", "R"}, {"H", "V"}, {"T", "P"}, {"D", "DD", "L"},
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
                hand = results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None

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

                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    frame42 = landmarks_to_frame(hand, aspect)
                    trace.append((hand.landmark[9].x * aspect, hand.landmark[9].y))

                    # Hiệu chuẩn H/V: thu mẫu đặc trưng thô từ bàn tay
                    if calibrating:
                        calib_i += 1
                        if calib_i % HV_SAMPLE_EVERY == 0:
                            hv_samples[calib_label].append(hv_features(hand.landmark))
                            calib_run += 1
                            if calib_run >= HV_RUN_SAMPLES:
                                calib_msg = f"Đủ lượt {calib_label}. Bấm 1/2 thu tiếp, 3 để lưu"
                                calib_label, calibrating = None, False

                    # 1. KÝ HIỆU ĐỘNG (dấu)
                    can_start = has_dynamic and freeze_static_timer == 0 and not calibrating and no_start_timer == 0
                    finished = segmenter.update(frame42, allow_start=can_start)
                    recording = segmenter.recording
                    speed = segmenter.speed

                    if finished is None and recording and len(segmenter.seg) > MAX_DYNAMIC_RECORD_FRAMES:
                        finished = list(segmenter.seg)
                        segmenter.reset()
                        recording = False

                    # Đang "ghi" lâu mà tay gần như không dịch chuyển: đó là tư thế tĩnh
                    # (ví dụ dấu mũ), huỷ nét để chữ/dấu tĩnh được nhận ngay
                    if finished is None and recording and len(segmenter.seg) >= JITTER_ABORT_FRAMES:
                        if trace_span(trace, len(segmenter.seg)) < JITTER_ABORT_SPAN:
                            segmenter.reset()
                            recording = False
                            no_start_timer = NO_START_FRAMES
                            dyn_debug = "Huy net: tay gan nhu dung yen (tu the tinh)"

                    if recording or speed > start_thr:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()

                    if finished is not None:
                        stable_counter, stable_label = 0, ""
                        prob_buf.clear()
                        span = trace_span(trace, len(finished))
                        if span < MIN_MARK_SPAN:
                            dyn_debug = f"Bo qua: net qua ngan (span={span:.3f} < {MIN_MARK_SPAN})"
                            status_msg = "Nét quá ngắn, vẽ dấu rộng hơn"
                        else:
                            seq = finalize_segment(finished)
                            if seq is None:
                                dyn_debug = f"Bo qua: chuoi khong hop le (span={span:.3f})"
                                status_msg = "Nét không hợp lệ"
                            else:
                                label, conf, label2, conf2 = classify_segment(dyn_model, dyn_scaler, seq)
                                dyn_debug = (f"Dong: {label} {pct(conf)} | #2 {label2} {pct(conf2)} "
                                             f"| span={span:.3f}")
                                if dynamic_kind(label, dyn_cfg) != "rest" and label != "REST" and conf >= min_conf:
                                    current_text = apply_dynamic(label, current_text, dyn_cfg)
                                    name = dyn_cfg.get(label, {}).get("name", label)
                                    status_msg = f"Đã đánh dấu: {name} ({pct(conf)})"
                                    freeze_static_timer = FREEZE_AFTER_MARK
                                else:
                                    status_msg = f"Không rõ dấu ({label} {pct(conf)})"
                        status_hold = STATUS_HOLD

                    # 2. KÝ HIỆU TĨNH
                    if not recording and finished is None and freeze_static_timer == 0 and not calibrating:
                        vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        proba = static_model.predict_proba([vec[:expected_dim]])[0]
                        prob_buf.append(np.asarray(proba, dtype=np.float64))
                        avg = np.mean(prob_buf, axis=0)

                        k1 = int(np.argmax(avg))
                        top_label = classes[k1]
                        grp = group_of(top_label)

                        # Độ tin cậy tính theo cả nhóm dễ nhầm; trong nhóm, hình học quyết định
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
                        debug_info = (f"Goc:{classes[raw_k]}({proba[raw_k] * 100:.0f}%) | TB:{top_label} "
                                      f"-> {stat_label} | nhom={group_mass * 100:.0f}% | hon={margin * 100:.0f}%")

                        if top_label.upper() in ("H", "V", "U"):
                            debug_info += " | " + hv_debug(hand.landmark)

                        target_stable = FAST_STABLE if stat_label in FAST_LABELS else REQUIRED_STABLE
                        stop_thr = DYNAMIC_STOP_THR_RELAXED if stat_label in ('M', 'N') else DYNAMIC_STOP_THR_NORMAL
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
                        action = "Đang chờ từ tiếp theo..."
                    else:
                        elapsed = now - (hand_absent_start_time or now)
                        action = f"Hạ tay nghỉ... ({elapsed:.1f}s)"
                elif calibrating:
                    action = f"HIỆU CHUẨN {calib_label}: {calib_run}/{HV_RUN_SAMPLES}"
                elif recording:
                    action = f"ĐANG VẼ DẤU... ({len(segmenter.seg)} frame)"
                elif status_hold > 0:
                    action = status_msg
                elif freeze_static_timer > 0:
                    action = "Đang chờ nét tiếp theo..."
                elif stat_label and str(stat_label).upper() != "SPACE":
                    shown = "Đ" if stat_label in ('DD', 'Đ') else stat_label
                    action = f"Đang giữ: {shown} ({stat_conf * 100:.0f}%)"
                else:
                    action = "Đang chờ bàn tay..."

                cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
                if stable_counter > 0 and freeze_static_timer == 0:
                    cur_target = FAST_STABLE if stable_label in FAST_LABELS else REQUIRED_STABLE
                    prog = int((w - 40) * min(stable_counter, cur_target) / cur_target)
                    cv2.rectangle(frame, (20, 54), (20 + prog, 60), (0, 255, 0), -1)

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
                    freeze_text = f" | Khoa={freeze_static_timer}" if freeze_static_timer > 0 else ""
                    items.append((
                        f"v={speed:.3f} | Bat>{start_thr:.3f} | FPS={fps:.0f}"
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