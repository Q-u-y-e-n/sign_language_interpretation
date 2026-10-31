"""
Thu thập CHỮ CÁI TĨNH -> data/processed/vietnamese_alphabet_landmarks.csv
(định dạng CSV giữ nguyên: label + feat_0..feat_62, nên dữ liệu cũ vẫn dùng chung được).

Cách dùng:  python src/data_collection/collect_static.py
  * Nhập nhãn (A, B, DD, SPACE, DAU_MU...), click vào cửa sổ camera, nhấn SPACE để BẬT/TẮT ghi.
  * Trong lúc ghi hãy xoay/nghiêng/dịch bàn tay nhẹ để dữ liệu đa dạng (tránh các frame giống hệt nhau).
  * ESC = dừng nhãn hiện tại (mẫu đã ghi vẫn được lưu), R = bỏ các mẫu vừa ghi của lần này.
"""
import os
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath("."))
from src.preprocessing.normalizer import extract_and_normalize_landmarks
from src.utils.helpers import (
    STATIC_CSV_PATH, open_camera, create_hands, draw_texts,
    load_labels_config, ensure_dir, mp_hands, mp_drawing,
)

SAMPLES_PER_CHAR = 200
SAMPLE_EVERY = 2          # lấy 1 trong mỗi 2 frame để bớt trùng lặp
COLS = ['label'] + [f'feat_{i}' for i in range(63)]


def count_existing(label):
    if not os.path.exists(STATIC_CSV_PATH):
        return 0
    try:
        col = pd.read_csv(STATIC_CSV_PATH, usecols=['label'])['label']
        return int((col == label).sum())
    except Exception:
        return 0


def save_records(records):
    if not records:
        print("-> Chưa có mẫu nào được ghi nhận.")
        return
    df = pd.DataFrame(records, columns=COLS)
    exists = os.path.exists(STATIC_CSV_PATH)
    df.to_csv(STATIC_CSV_PATH, mode='a' if exists else 'w', header=not exists, index=False)
    print(f"-> [THÀNH CÔNG] Đã lưu {len(records)} mẫu của [{records[0][0]}] vào {STATIC_CSV_PATH}")


def collect_label(cap, hands, label):
    window = f"Thu thap chu tinh: [{label}]"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    recording, frame_idx = False, 0
    records = []

    while len(records) < SAMPLES_PER_CHAR:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)

        hand_found = bool(results.multi_hand_landmarks)
        if hand_found:
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            if recording:
                frame_idx += 1
                if frame_idx % SAMPLE_EVERY == 0:
                    vec = extract_and_normalize_landmarks(results.multi_hand_landmarks)[:63]
                    records.append([label] + [float(v) for v in vec])

        cv2.rectangle(frame, (0, 0), (w, 65), (35, 35, 35), -1)
        prog = int((w - 40) * len(records) / SAMPLES_PER_CHAR)
        cv2.rectangle(frame, (20, h - 25), (20 + prog, h - 10), (0, 255, 0), -1)

        if recording:
            title = f"ĐANG GHI [{label}]: {len(records)}/{SAMPLES_PER_CHAR}"
            color = (0, 255, 0)
        else:
            title = f"Chữ [{label}] | SPACE = bắt đầu ghi | ESC = xong"
            color = (255, 255, 0)
        items = [(title, (20, 16), color, 26)]
        if recording and not hand_found:
            items.append(("CẢNH BÁO: chưa thấy bàn tay!", (20, 80), (255, 60, 60), 24))
        frame = draw_texts(frame, items)

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 32:
            recording = not recording
        elif key in (ord('r'), ord('R')):
            records.clear()
            recording = False

    cv2.destroyWindow(window)
    return records


def main():
    ensure_dir(os.path.dirname(STATIC_CSV_PATH))
    cfg = load_labels_config()
    hint = ", ".join(cfg.get("static_gestures", {}).keys()) or "A, B, C, D, DD, E..."
    print(f"Các nhãn gợi ý: {hint}")

    cap = open_camera()
    if cap is None:
        print("[Lỗi] Không thể kết nối Camera!")
        return

    try:
        with create_hands() as hands:
            while True:
                label = input("\nNhập chữ cái tĩnh cần thu thập (Enter để thoát): ").strip().upper()
                if not label:
                    break
                print(f"Hiện có {count_existing(label)} mẫu của [{label}]. Mục tiêu thêm: {SAMPLES_PER_CHAR}.")
                save_records(collect_label(cap, hands, label))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
