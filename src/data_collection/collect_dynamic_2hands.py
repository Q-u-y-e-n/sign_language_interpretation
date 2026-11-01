"""
Thu thập chuỗi landmarks cử chỉ động (84 chiều):
- Đưa tay vào khung hình: Tự động BẮT ĐẦU GHI (REC).
- Rút tay khỏi khung hình: Tự động KẾT THÚC VÀ LƯU MẪU.
- Tự động nội suy/resample về đúng 30 frame chuẩn cho mô hình.
Chạy: python src/data_collection/collect_dynamic_2hands.py
"""
import os
import cv2
import time
import pickle
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

SAVE_DIR = "data/processed/dynamic_data"
NUM_SAMPLES = 40          # Mục tiêu số mẫu cần thu
TARGET_FRAMES = 30        # Chuẩn hóa về 30 frame mỗi mẫu
MIN_VALID_FRAMES = 8      # Số frame tối thiểu để coi là một lần làm cử chỉ hợp lệ (tránh chạm tay nhầm)

os.makedirs(SAVE_DIR, exist_ok=True)


def extract_84d(results, aspect):
    """Trích xuất 84 chiều (42 tay trái + 42 tay phải)."""
    left_vec = [0.0] * 42
    right_vec = [0.0] * 42
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            vec = []
            for lm in hand_lms.landmark:
                vec.extend([lm.x * aspect, lm.y])
            if label == "Left":
                left_vec = vec
            else:
                right_vec = vec
    return left_vec + right_vec


def resample_sequence(frames, target_len=30):
    """Nội suy chuỗi frame thực tế (dài/ngắn bất kỳ) về đúng target_len frame."""
    arr = np.array(frames, dtype=np.float32)
    n = len(arr)
    if n == target_len:
        return arr.tolist()
    # Nội suy tuyến tính theo trục thời gian
    idx_old = np.linspace(0, n - 1, num=n)
    idx_new = np.linspace(0, n - 1, num=target_len)
    resampled = np.zeros((target_len, arr.shape[1]), dtype=np.float32)
    for dim in range(arr.shape[1]):
        resampled[:, dim] = np.interp(idx_new, idx_old, arr[:, dim])
    return resampled.tolist()


def main():
    label_name = input("Nhập tên nhãn muốn thu (VD: TOI_1, CAM_ON_1): ").strip().upper()
    if not label_name:
        return

    label_dir = os.path.join(SAVE_DIR, label_name)
    os.makedirs(label_dir, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    sample_count = len([f for f in os.listdir(label_dir) if f.endswith(".pkl")])
    print(f"\n-> Nhãn: {label_name}")
    print(f"-> Hiện có: {sample_count}/{NUM_SAMPLES} mẫu.")
    print("-> QUY TẮC: Đưa tay vào camera = BẮT ĐẦU GHI | Rút tay ra = LƯU MẪU.\n")

    current_recording = []
    is_recording = False
    status_msg = "Dua tay vao camera de bat dau..."
    status_color = (0, 255, 255)

    while sample_count < NUM_SAMPLES:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        aspect = w / h

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        hand_present = results.multi_hand_landmarks is not None and len(results.multi_hand_landmarks) > 0

        if hand_present:
            # Vẽ landmark lên màn hình
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            vec84 = extract_84d(results, aspect)

            if not is_recording:
                # BẮT ĐẦU GHI KHI VỪA THẤY TAY
                is_recording = True
                current_recording = [vec84]
            else:
                # TIẾP TỤC GHI TRONG KHI CÒN TAY
                current_recording.append(vec84)

            status_msg = f"DANG GHI NHOM: {len(current_recording)} frames"
            status_color = (0, 0, 255)
        else:
            if is_recording:
                # VỪA RÚT TAY KHỎI KHUNG HÌNH -> KẾT THÚC VÀ LƯU MẪU
                is_recording = False
                if len(current_recording) >= MIN_VALID_FRAMES:
                    # Chuẩn hóa về 30 frame
                    seq_30 = resample_sequence(current_recording, TARGET_FRAMES)
                    save_path = os.path.join(label_dir, f"sample_{int(time.time()*1000)}.pkl")
                    with open(save_path, "wb") as f:
                        pickle.dump(seq_30, f)

                    sample_count += 1
                    status_msg = f"DA LUU MAU {sample_count}/{NUM_SAMPLES}!"
                    status_color = (0, 255, 0)
                    print(f"-> Đã lưu mẫu {sample_count}/{NUM_SAMPLES} ({len(current_recording)} frames gốc -> 30 frames)")
                else:
                    status_msg = "Bo qua: Rut tay qua nhanh (< 8 frames)"
                    status_color = (0, 165, 255)
                current_recording = []

        # Hiển thị giao diện hướng dẫn
        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        cv2.putText(frame, f"[{label_name}] Mau: {sample_count}/{NUM_SAMPLES}", (20, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status_msg, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow("Thu thap du lieu cu chi dong", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC để thoát
            break

    print(f"\nHoàn tất thu thập cho nhãn: {label_name}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()