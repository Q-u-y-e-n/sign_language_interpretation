import os
import sys
import glob
import time
import cv2
import numpy as np

sys.path.append(os.path.abspath("."))
from src.utils.helpers import open_camera, create_hands, mp_hands, mp_drawing
from src.preprocessing.dynamic_features import landmarks_to_frame, fill_missing

# 7 nhãn đang trống + bổ sung thêm mẫu REST (nhấn S để bỏ qua nhãn nếu không cần thu thêm)
LABELS = ["HANH_PHUC", "CAM_THAY", "XIN_LOI", "BAO_NHIEU", "THAT_VONG", "BUON", "KHO_CHIU", "REST"]
SAMPLES_PER_LABEL = 35
DATA_ROOT = os.path.join("data", "processed", "dynamic_data")


def next_sample_path(label_dir):
    existing = glob.glob(os.path.join(label_dir, "*.npy"))
    idx = len(existing) + 1
    while os.path.exists(os.path.join(label_dir, f"sample_{idx:03d}.npy")):
        idx += 1
    return os.path.join(label_dir, f"sample_{idx:03d}.npy")


def main():
    os.makedirs(DATA_ROOT, exist_ok=True)
    cap = open_camera()
    hands = create_hands()
    if cap is None or not cap.isOpened():
        print("[Lỗi] Không mở được camera.")
        return

    for lbl in LABELS:
        out_dir = os.path.join(DATA_ROOT, lbl)
        os.makedirs(out_dir, exist_ok=True)
        existing_cnt = len(glob.glob(os.path.join(out_dir, "*.npy")))
        target = 15 if lbl == "REST" else SAMPLES_PER_LABEL
        collected = 0
        recording = False
        buf_h1, buf_h2 = [], []
        last_toggle = 0.0

        print(f"\n=== Nhãn: {lbl} (hiện có {existing_cnt} mẫu, cần thu thêm {target} mẫu) ===")
        print("Nhấn [SPACE] để BẮT ĐẦU / LƯU | Nhấn [S] để sang nhãn kế | Nhấn [ESC] để thoát.")

        while collected < target:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            aspect = w / h

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            multi = res.multi_hand_landmarks or []
            for hl in multi:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            if recording:
                h1 = multi[0] if len(multi) >= 1 else None
                h2 = multi[1] if len(multi) >= 2 else None
                buf_h1.append(landmarks_to_frame(h1, aspect))
                buf_h2.append(landmarks_to_frame(h2, aspect))

            status = f"[{lbl}] +{collected}/{target} (Tong: {existing_cnt + collected}) | " + (
                f"DANG GHI ({len(buf_h1)}f) - SPACE luu" if recording else "SPACE bat dau"
            )
            cv2.putText(frame, status, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (0, 255, 120) if recording else (0, 220, 255), 2)
            cv2.imshow("Thu thap mau dong VSL", frame)

            key = cv2.waitKey(15) & 0xFF
            now = time.time()
            if key == 27:
                cap.release()
                hands.close()
                cv2.destroyAllWindows()
                return
            elif key in (ord('s'), ord('S')):
                break
            elif key == 32 and (now - last_toggle > 0.35):
                last_toggle = now
                if not recording:
                    buf_h1, buf_h2 = [], []
                    recording = True
                else:
                    recording = False
                    f1 = fill_missing(buf_h1)
                    if f1 is not None and len(f1) >= 6:
                        f2 = fill_missing(buf_h2)
                        if f2 is None:
                            f2 = np.zeros_like(f1, dtype=np.float32)
                        seq84 = np.concatenate([f1, f2], axis=1).astype(np.float32)
                        save_fp = next_sample_path(out_dir)
                        np.save(save_fp, seq84)
                        collected += 1
                        print(f"  -> Đã lưu {save_fp} ({len(seq84)} frame)")
                    else:
                        print("  -> Mẫu quá ngắn hoặc không thấy tay, bỏ qua.")
                    buf_h1, buf_h2 = [], []

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("\nHoàn tất thu thập!")


if __name__ == "__main__":
    main()
