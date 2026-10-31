"""
Nhận diện ngôn ngữ ký hiệu tiếng Việt theo thời gian thực (QIPEDC).
"""
import os
import sys
import time
import pickle
import warnings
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
    open_camera, create_hands, draw_texts, load_labels_config, refine_static_label,
    mp_hands, mp_drawing,
)

REQUIRED_STABLE = 10
STATIC_MIN_CONF = 0.50
STATUS_HOLD = 35
MARK_LABELS = {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG', 'CHAM', 'PHAY'}
DROP_HAND_SPACE_DELAY = 1.0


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


def main():
    static_model = load_pickle(STATIC_MODEL_PATH)
    if static_model is None:
        print(f"[Lỗi] Chưa có mô hình tĩnh: {STATIC_MODEL_PATH}")
        return

    dyn_model = load_pickle(DYNAMIC_MODEL_PATH)
    dyn_scaler = load_pickle(DYNAMIC_SCALER_PATH)
    has_dynamic = dyn_model is not None and dyn_scaler is not None
    if has_dynamic:
        print(f"-> Nạp mô hình động thành công. Danh mục dấu: {list(dyn_model.classes_)}")
    else:
        print("[Cảnh báo] Chưa có mô hình động.")

    cfg = load_labels_config()
    dyn_cfg = cfg.get("dynamic_labels", {})
    settings = cfg.get("dynamic_settings", {})
    min_conf = float(settings.get("min_confidence", 0.40))
    cooldown_frames = int(settings.get("cooldown_frames", 12))

    cap = open_camera()
    if cap is None:
        print("[Lỗi] Không thể mở Camera!")
        return

    window = "Nhan Dien Ngon Ngu Ky Hieu Tieng Viet"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    current_text = ""
    stable_label, stable_counter, last_added_label = "", 0, ""
    static_lock, lock_label = False, None
    cooldown = 0
    status_msg, status_hold = "", 0
    show_debug = True
    fps, t_prev = 0.0, time.time()
    segmenter = MotionSegmenter()

    hand_absent_start_time = None
    space_inserted_on_drop = False

    try:
        with create_hands() as hands:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    cv2.waitKey(10)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = time.time()
                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                hand = results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None

                if cooldown > 0:
                    cooldown -= 1
                if status_hold > 0:
                    status_hold -= 1

                # ================= XỬ LÝ TRẠNG THÁI BÀN TAY =================
                if hand is not None:
                    hand_absent_start_time = None
                    space_inserted_on_drop = False

                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    frame42 = landmarks_to_frame(hand, w / h)

                    # KÝ HIỆU ĐỘNG: Tự động tách nét bằng vận tốc chuyển động
                    finished = segmenter.update(frame42, allow_start=(has_dynamic and cooldown == 0))
                    recording = segmenter.recording
                    speed = segmenter.speed

                    if finished is not None:
                        stable_counter, stable_label, last_added_label = 0, "", ""
                        seq = finalize_segment(finished)
                        if seq is None:
                            status_msg, status_hold = "Nét quá ngắn / mất tay", STATUS_HOLD
                        else:
                            label, conf, label2, conf2 = classify_segment(dyn_model, dyn_scaler, seq)
                            print(f"[Động] {label} ({conf:.2f}) | Phụ: {label2} ({conf2:.2f}) | {len(seq)} frame")

                            if dynamic_kind(label, dyn_cfg) == "rest" or label == "REST" or conf < min_conf:
                                status_msg = f"Bỏ qua: {label} ({conf * 100:.0f}%)"
                            else:
                                current_text = apply_dynamic(label, current_text, dyn_cfg)
                                name = dyn_cfg.get(label, {}).get("name", label)
                                status_msg = f"Nhận diện: {name} ({conf * 100:.0f}%)"
                                cooldown = cooldown_frames
                                static_lock, lock_label = True, None
                            status_hold = STATUS_HOLD

                    # CHỮ CÁI TĨNH
                    stat_label, stat_conf = None, 0.0
                    if not recording and finished is None:
                        vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)
                        expected_dim = getattr(static_model, "n_features_in_", 63)
                        proba = static_model.predict_proba([vec[:expected_dim]])[0]
                        k = int(np.argmax(proba))
                        stat_conf = float(proba[k])
                        raw_label = str(static_model.classes_[k])
                        stat_label = refine_static_label(hand.landmark, raw_label)

                        # Nếu bộ lọc hình học khẳng định chắc chắn các ký hiệu đặc thù
                        if stat_label in ('X', 'DD', 'H', 'Y') and stat_conf < 0.50:
                            stat_conf = 0.75

                        if static_lock:
                            if lock_label is None:
                                lock_label = stat_label
                            elif stat_label != lock_label and stat_conf > STATIC_MIN_CONF:
                                static_lock = False

                        holding = speed < STOP_THR
                        if holding and not static_lock and stat_conf > STATIC_MIN_CONF:
                            if stat_label == stable_label:
                                stable_counter += 1
                                if stable_counter >= REQUIRED_STABLE and stat_label != last_added_label:
                                    current_text = apply_static_char(current_text, stat_label)
                                    last_added_label = stat_label
                            else:
                                stable_label, stable_counter = stat_label, 0
                        else:
                            stable_counter = 0

                else:
                    recording = False
                    speed = 0.0
                    stable_label, stable_counter, last_added_label = "", 0, ""
                    static_lock, lock_label = False, None
                    stat_label = None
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
                elif recording:
                    action = f"ĐANG GHI DẤU... ({len(segmenter.seg)} frame)"
                elif status_hold > 0:
                    action = status_msg
                elif stat_label:
                    shown = "Đ" if stat_label in ('DD', 'Đ') else ("DẤU CÁCH" if stat_label == "SPACE" else stat_label)
                    action = f"Đang giữ: {shown} ({stat_conf * 100:.0f}%)"
                    if static_lock:
                        action += " [Đổi tay để gõ tiếp]"
                else:
                    action = "Đang chờ bàn tay..."

                cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
                if stable_counter > 0:
                    prog = int((w - 40) * min(stable_counter, REQUIRED_STABLE) / REQUIRED_STABLE)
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
                    items.append((
                        f"v={speed:.3f} | Bat>{START_THR} | Dung<{STOP_THR} | FPS={fps:.0f}"
                        f"{' [REC]' if recording else ''}",
                        (20, 72), (200, 200, 200), 16))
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
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()