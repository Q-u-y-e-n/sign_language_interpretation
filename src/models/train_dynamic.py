"""
Train model KÝ HIỆU ĐỘNG (dấu thanh + dấu câu + từ ngữ + REST).

Chạy từ thư mục gốc:
    python src/models/train_dynamic.py                  # train từ data/processed/dynamic_data
    python src/models/train_dynamic.py --import-videos  # nhập thêm video cũ trong data/raw/dynamic_videos rồi train
    python src/models/train_dynamic.py --aug 20         # tăng số mẫu augment trên mỗi mẫu gốc

Quy trình: nội suy frame mất tay -> cắt phần đứng yên -> trích đặc trưng quỹ đạo + hình dạng
-> augment (chỉ trên tập train) -> SVM RBF. Đánh giá bằng cross-validation theo MẪU GỐC
(augment không bao giờ lọt vào tập test), rồi train lại trên toàn bộ dữ liệu để lưu.
"""
import os
import sys
import glob
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.abspath("."))
from src.preprocessing.dynamic_features import (
    FRAME_DIM, MIN_SEG_FRAMES, fill_missing, trim_segment,
    sequence_features, augment_sequence, landmarks_to_frame,
)
from src.utils.helpers import (
    DYNAMIC_DIR, RAW_VIDEO_DIR, DYNAMIC_MODEL_PATH, DYNAMIC_SCALER_PATH,
    ensure_dir, create_hands,
)

SEED = 42


# --------------------------------------------------------------------------
# Nhập video cũ -> .npy (video cũ đã được lật gương lúc thu nên KHÔNG lật lại)
# --------------------------------------------------------------------------
def import_videos(force=False):
    import cv2
    if not os.path.isdir(RAW_VIDEO_DIR):
        print(f"[Bỏ qua] Không có thư mục {RAW_VIDEO_DIR}")
        return
    total = 0
    for label in sorted(os.listdir(RAW_VIDEO_DIR)):
        vdir = os.path.join(RAW_VIDEO_DIR, label)
        if not os.path.isdir(vdir):
            continue
        out_dir = ensure_dir(os.path.join(DYNAMIC_DIR, label))
        for f in sorted(glob.glob(os.path.join(vdir, "*.mp4"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            out = os.path.join(out_dir, (stem if stem.startswith("seq_") else "old_" + stem) + ".npy")
            if os.path.exists(out) and not force:
                continue
            cap = cv2.VideoCapture(f)
            frames = []
            with create_hands() as hands:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frames.append(landmarks_to_frame(res.multi_hand_landmarks[0], w / h)
                                  if res.multi_hand_landmarks else None)
            cap.release()
            seq = fill_missing(frames)
            if seq is None:
                print(f"[Bỏ qua] {label}/{os.path.basename(f)}: không thấy tay")
                continue
            # lưu bản THÔ (có NaN) để quá trình train tự nội suy giống mọi mẫu khác
            raw = np.array([np.full(FRAME_DIM, np.nan, dtype=np.float32) if fr is None else fr for fr in frames],
                           dtype=np.float32)
            np.save(out, raw)
            total += 1
    print(f"-> Đã nhập {total} video thành .npy")


# --------------------------------------------------------------------------
# Dữ liệu
# --------------------------------------------------------------------------
def load_samples():
    samples, bad_format, too_short = [], 0, 0
    if not os.path.isdir(DYNAMIC_DIR):
        return samples
    for label in sorted(os.listdir(DYNAMIC_DIR)):
        ldir = os.path.join(DYNAMIC_DIR, label)
        if not os.path.isdir(ldir):
            continue
        
        # Tìm cả file .npy và .pkl
        files = sorted(glob.glob(os.path.join(ldir, "*.npy")) + glob.glob(os.path.join(ldir, "*.pkl")))
        for f in files:
            if f.endswith(".npy"):
                arr = np.load(f)
            else:
                with open(f, "rb") as pkl_f:
                    data = pickle.load(pkl_f)
                arr = np.array(data, dtype=np.float32)

            # Nếu dữ liệu 84 chiều (2 tay), lấy 42 chiều tay chính hoặc co về FRAME_DIM để khớp hàm trích đặc trưng
            if arr.ndim == 2 and arr.shape[1] > FRAME_DIM:
                arr = arr[:, :FRAME_DIM]

            if arr.ndim != 2 or arr.shape[1] != FRAME_DIM:
                bad_format += 1
                continue
            seq = fill_missing(arr)
            if seq is None or len(trim_segment(seq)) < MIN_SEG_FRAMES:
                too_short += 1
                continue
            samples.append((label, seq))
            
    if bad_format:
        print(f"[Cảnh báo] Bỏ qua {bad_format} file sai định dạng.")
    if too_short:
        print(f"[Cảnh báo] Bỏ qua {too_short} mẫu quá ngắn / mất tay.")
    return samples

def build_features(samples, aug_per_sample):
    rng = np.random.default_rng(SEED)
    base, aug = [], []
    for _, seq in samples:
        base.append(sequence_features(trim_segment(seq)))
        aug.append([sequence_features(trim_segment(augment_sequence(seq, rng)))
                    for _ in range(aug_per_sample)])
    return np.array(base), np.array(aug)      # (N, D), (N, A, D)


def make_clf(probability):
    return SVC(C=10, kernel="rbf", gamma="scale", class_weight="balanced",
               probability=probability, random_state=SEED)


def assemble_train(Xb, Xa, y, idx):
    a = Xa.shape[1]
    X = np.vstack([Xb[idx], Xa[idx].reshape(-1, Xb.shape[1])])
    yy = np.concatenate([y[idx], np.repeat(y[idx], a)])
    return X, yy


def cross_validate(Xb, Xa, y):
    labels = sorted(set(y))
    n_splits = min(5, min(int((y == l).sum()) for l in labels))
    if n_splits < 2:
        print("[Cảnh báo] Có nhãn chỉ có 1 mẫu, bỏ qua cross-validation.")
        return
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(Xb, y):
        Xtr, ytr = assemble_train(Xb, Xa, y, tr)
        sc = StandardScaler().fit(Xtr)
        clf = make_clf(False).fit(sc.transform(Xtr), ytr)
        pred[te] = clf.predict(sc.transform(Xb[te]))
    print(f"\n-> ĐỘ CHÍNH XÁC (cross-validation {n_splits}-fold trên mẫu gốc): {accuracy_score(y, pred) * 100:.2f}%\n")
    print(classification_report(y, pred, zero_division=0))
    cm = confusion_matrix(y, pred, labels=labels)
    print("Ma trận nhầm lẫn (hàng = thật, cột = đoán):")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())


def train(aug_per_sample):
    samples = load_samples()
    if not samples:
        print(f"[Lỗi] Chưa có dữ liệu trong {DYNAMIC_DIR}. Hãy chạy collect_dynamic_video.py "
              f"hoặc thêm --import-videos.")
        return
    y = np.array([s[0] for s in samples])
    counts = pd.Series(y).value_counts().sort_index()
    print("Số mẫu mỗi nhãn:")
    print(counts.to_string())
    if len(counts) < 2:
        print("[Lỗi] Cần ít nhất 2 nhãn (nhớ thu cả REST).")
        return
    if "REST" not in counts.index:
        print("[Cảnh báo] Chưa có nhãn REST: model sẽ coi mọi chuyển động là một ký hiệu!")
    low = counts[counts < 20]
    if len(low):
        print(f"[Cảnh báo] Nhãn ít mẫu (<20): {list(low.index)}")

    print("\nĐang trích đặc trưng + augment...")
    Xb, Xa = build_features(samples, aug_per_sample)
    print(f"Mẫu gốc: {len(Xb)}, số chiều: {Xb.shape[1]}, augment: {aug_per_sample}/mẫu")

    cross_validate(Xb, Xa, y)

    print("\nĐang train mô hình cuối trên toàn bộ dữ liệu...")
    all_idx = np.arange(len(y))
    Xtr, ytr = assemble_train(Xb, Xa, y, all_idx)
    scaler = StandardScaler().fit(Xtr)
    clf = make_clf(True).fit(scaler.transform(Xtr), ytr)

    ensure_dir(os.path.dirname(DYNAMIC_MODEL_PATH))
    with open(DYNAMIC_MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(DYNAMIC_SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"-> Đã lưu {DYNAMIC_MODEL_PATH} và {DYNAMIC_SCALER_PATH}")
    print(f"-> Các lớp: {list(clf.classes_)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-videos", action="store_true", help="nhập video trong data/raw/dynamic_videos")
    ap.add_argument("--force", action="store_true", help="trích lại landmark kể cả khi đã có .npy")
    ap.add_argument("--aug", type=int, default=12, help="số mẫu augment trên mỗi mẫu gốc")
    args = ap.parse_args()
    if args.import_videos:
        import_videos(force=args.force)
    train(args.aug)
