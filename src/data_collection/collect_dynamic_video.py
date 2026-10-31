"""
Thu thập KÝ HIỆU ĐỘNG (dấu thanh, dấu câu, từ ngữ, và REST = không phải ký hiệu).

Cách dùng:  python src/data_collection/collect_dynamic_video.py

Mỗi mẫu: đếm ngược ngắn -> "SẴN SÀNG" -> bạn làm ký hiệu. Chương trình TỰ phát hiện lúc tay
bắt đầu / kết thúc chuyển động (cùng thuật toán với lúc chạy thật) rồi lưu:
    data/processed/dynamic_data/<NHÃN>/seq_XXXX.npy   (21 điểm x,y THÔ của mọi frame)
    data/raw/dynamic_videos/<NHÃN>/seq_XXXX.mp4       (video gốc, để xử lý lại sau nếu cần)

Phím:  U = xóa mẫu vừa lưu (làm sai)   |   ESC = xong nhãn này

Gợi ý quan trọng:
  * Luôn dùng cùng một tay, cùng khoảng cách camera như lúc dùng thật.
  * Thu nhãn REST nhiều (60-80 mẫu): chuyển động tự nhiên KHÔNG phải ký hiệu
    (đổi chữ cái, đưa tay vào/ra khung hình...). Đây là thứ giúp model biết "không phải dấu".
  * Mỗi ký hiệu nên có 40+ mẫu, thay đổi tốc độ / vị trí / góc tay một chút.
"""
import os
import sys
import glob
import time
from collections import deque

import cv2
import numpy as np

sys.path.append(os.path.abspath("."))
from src.preprocessing.dynamic_features import (
    landmarks_to_frame, frames_to_array, finalize_segment, MotionSegmenter,
    MAX_SEG_FRAMES, START_THR, STOP_THR,
)
from src.utils.helpers import (
    DYNAMIC_DIR, RAW_VIDEO_DIR, open_camera, create_hands, draw_texts,
    load_labels_config, ensure_dir, mp_hands, mp_drawing,
)

SAVE_VIDEO = True
PREPARE_SECONDS = 1.2
ARMED_TIMEOUT = 8.0
DEFAULT_SAMPLES = 40
DEFAULT_REST_SAMPLES = 80


def count_samples(folder):
    return len(glob.glob(os.path.join(folder, "*.npy")))


def next_index(folder):
    ids = []
    for p in glob.glob(os.path.join(folder, "seq_*.npy")):
        try:
            ids.append(int(os.path.basename(p)[4:-4]))
        except ValueError:
            pass
    return max(ids) + 1 if ids else 0


def collect_label(cap, hands, label, info, target_total):
    folder = ensure_dir(os.path.join(DYNAMIC_DIR, label))
    vfolder = ensure_dir(os.path.join(RAW_VIDEO_DIR, label))
    count = count_samples(folder)
    next_id = next_index(folder)
    saved_stack = []

    window = f"Thu thap cu chi dong: [{label}]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    segmenter = MotionSegmenter()
    frame_buf = deque(maxlen=MAX_SEG_FRAMES + 20)
    state, t_state = "PREPARE", time.time()
    msg, msg_until, peak = "", 0.0, 0.0
    desc = info.get("desc", "")

    while count < target_total:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if SAVE_VIDEO:
            frame_buf.append(frame.copy())

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        hand = results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None
        frame42 = landmarks_to_frame(hand, w / h) if hand is not None else None
        if hand is not None:
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        now = time.time()
        if state == "PREPARE":
            segmenter.reset()
            peak = 0.0
            if now - t_state >= PREPARE_SECONDS:
                state, t_state = "ARMED", now
        else:
            finished = segmenter.update(frame42, allow_start=True)
            if segmenter.recording:
                peak = max(peak, segmenter.speed)
            if finished is not None:
                if finalize_segment(finished) is None:
                    msg, msg_until = "Nét không hợp lệ (quá ngắn / mất tay) - làm lại", now + 2
                else:
                    path = os.path.join(folder, f"seq_{next_id:04d}.npy")
                    np.save(path, frames_to_array(finished))
                    vpath = None
                    if SAVE_VIDEO:
                        vpath = os.path.join(vfolder, f"seq_{next_id:04d}.mp4")
                        vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
                        for fr in list(frame_buf)[-len(finished):]:
                            vw.write(fr)
                        vw.release()
                    saved_stack.append((path, vpath))
                    count += 1
                    next_id += 1
                    msg, msg_until = f"Đã lưu mẫu {count}/{target_total}  (tốc độ đỉnh {peak:.2f}, {len(finished)} frame)", now + 2
                state, t_state = "PREPARE", now
            elif state == "ARMED" and not segmenter.recording and now - t_state > ARMED_TIMEOUT:
                msg, msg_until = "Hết giờ, chuẩn bị lại", now + 2
                state, t_state = "PREPARE", now

        # ---- Giao diện ----
        cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
        cv2.rectangle(frame, (0, h - 70), (w, h), (20, 20, 20), -1)
        prog = int((w - 40) * count / target_total)
        cv2.rectangle(frame, (20, h - 12), (20 + prog, h - 6), (0, 255, 0), -1)

        if state == "PREPARE":
            left = max(PREPARE_SECONDS - (now - t_state), 0)
            title, color = f"[{label}] Chuẩn bị mẫu {count + 1}/{target_total}...  {left:.1f}s", (255, 200, 0)
        elif segmenter.recording:
            title, color = f"[{label}] ĐANG GHI: {len(segmenter.seg)} frame", (0, 255, 0)
        else:
            title, color = f"[{label}] SẴN SÀNG - hãy làm ký hiệu", (0, 255, 255)

        items = [
            (title, (20, 16), color, 26),
            (desc[:70], (20, h - 66), (200, 200, 200), 18),
            (f"v={segmenter.speed:.3f}  (bắt đầu >{START_THR}, kết thúc <{STOP_THR})   U=xóa mẫu cuối  ESC=xong",
             (20, h - 40), (150, 150, 150), 16),
        ]
        if msg and now < msg_until:
            items.append((msg, (20, 75), (255, 255, 0), 22))
        frame = draw_texts(frame, items)

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord('u'), ord('U')) and saved_stack:
            path, vpath = saved_stack.pop()
            for p in (path, vpath):
                if p and os.path.exists(p):
                    os.remove(p)
            count -= 1
            msg, msg_until = f"Đã xóa mẫu cuối. Còn {count}/{target_total}", now + 2
            state, t_state = "PREPARE", now

    cv2.destroyWindow(window)
    print(f"-> [{label}] hiện có {count_samples(folder)} mẫu.")


def main():
    cfg = load_labels_config()
    dyn = cfg.get("dynamic_labels")
    if not dyn:
        print("[Lỗi] labels_config.json thiếu mục 'dynamic_labels'.")
        return

    print("=" * 70)
    print("DANH MỤC KÝ HIỆU ĐỘNG:")
    for k, v in dyn.items():
        n = count_samples(os.path.join(DYNAMIC_DIR, k))
        print(f"  [{k}] ({v.get('type', '?')}, đã có {n}) {v.get('desc', '')}")
    print("=" * 70)

    cap = open_camera()
    if cap is None:
        print("[Lỗi] Không thể kết nối Camera!")
        return

    try:
        with create_hands() as hands:
            while True:
                target = input("\nNhập mã ký hiệu cần thu thập (Enter để thoát): ").strip().upper()
                if not target:
                    break
                if target not in dyn:
                    print(f"[Lỗi] Mã '{target}' không có trong labels_config.json")
                    continue
                info = dyn[target]
                default_n = info.get("samples", DEFAULT_REST_SAMPLES if info.get("type") == "rest" else DEFAULT_SAMPLES)
                raw = input(f"Tổng số mẫu muốn có cho [{target}] (Enter = {default_n}): ").strip()
                total = int(raw) if raw.isdigit() else default_n
                collect_label(cap, hands, target, info, total)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
