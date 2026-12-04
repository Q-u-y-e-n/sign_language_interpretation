"""
Huấn luyện mô hình nhận diện cử chỉ động (357 chiều) & Tự động sinh metadata 1 tay / 2 tay
từ chính dữ liệu mẫu (tự động nhận diện mọi định dạng file trong data/processed/dynamic_data).
Chạy: python src/models/train_dynamic.py
"""
import os
import sys
import json
import glob
import pickle
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath("."))
from src.preprocessing.dynamic_features import (
    load_sequence_with_hand_info, finalize_segment, augment_sequence,
    find_dynamic_data_dir,
)
from src.utils.helpers import DYNAMIC_MODEL_PATH, DYNAMIC_SCALER_PATH

DYNAMIC_META_PATH = os.path.join("saved_models", "dynamic_meta.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None, help="Đường dẫn thư mục dữ liệu động (tùy chọn)")
    parser.add_argument("--exclude", nargs="*", default=[], help="Các nhãn bỏ qua nếu cần")
    parser.add_argument("--aug", type=int, default=12, help="Số mẫu tăng cường trên mỗi mẫu gốc")
    args = parser.parse_args()

    exclude_set = {x.strip().upper() for x in args.exclude}
    data_root = args.data_dir or find_dynamic_data_dir()
    if data_root is None or not os.path.isdir(data_root):
        print("[Lỗi] Không tự động tìm thấy thư mục dữ liệu động. Hãy truyền --data-dir <đường_dẫn>.")
        return

    print(f"-> Đang sử dụng thư mục dữ liệu: {data_root}\n")
    rng = np.random.default_rng(42)
    X_orig, y_orig = [], []
    X_all, y_all = [], []
    hand_count_meta = {}

    print("Số mẫu mỗi nhãn & số bàn tay tự nhận diện từ dữ liệu:")
    for entry in sorted(os.listdir(data_root)):
        label_dir = os.path.join(data_root, entry)
        if not os.path.isdir(label_dir):
            continue
        lbl = entry.strip().upper()
        if lbl in exclude_set:
            continue

        files = sorted(glob.glob(os.path.join(label_dir, "*")))
        raw_seqs = []
        hand_votes = []
        for fp in files:
            seq, n_hands = load_sequence_with_hand_info(fp)
            if seq is not None:
                raw_seqs.append(seq)
                hand_votes.append(n_hands)

        if not raw_seqs:
            # In chẩn đoán nếu thư mục có file nhưng không đọc được để kiểm tra ngay
            if files:
                sample_ext = os.path.splitext(files[0])[1]
                print(f"  [Bỏ qua] {lbl:<14} ({len(files)} file {sample_ext} không đúng cấu trúc chuỗi)")
            continue

        inferred_hands = 2 if (sum(1 for h in hand_votes if h >= 2) / len(hand_votes)) >= 0.40 else 1
        hand_count_meta[lbl] = inferred_hands
        print(f"  {lbl:<14} {len(raw_seqs):>3} mẫu  |  {inferred_hands} tay (tự động)")

        for seq in raw_seqs:
            feat = finalize_segment(seq)
            if feat is not None:
                X_orig.append(feat)
                y_orig.append(lbl)
                X_all.append(feat)
                y_all.append(lbl)

            for _ in range(args.aug):
                aug_seq = augment_sequence(seq, rng)
                aug_feat = finalize_segment(aug_seq)
                if aug_feat is not None:
                    X_all.append(aug_feat)
                    y_all.append(lbl)

    if not X_orig:
        print("[Lỗi] Không trích xuất được mẫu hợp lệ nào!")
        return

    X_orig = np.asarray(X_orig, dtype=np.float32)
    y_orig = np.asarray(y_orig)
    X_all = np.asarray(X_all, dtype=np.float32)
    y_all = np.asarray(y_all)

    print(f"\nMẫu gốc: {len(X_orig)} ({len(hand_count_meta)} lớp), số chiều đặc trưng: {X_orig.shape[1]}, augment: {args.aug}/mẫu")

    scaler = StandardScaler()
    X_orig_sc = scaler.fit_transform(X_orig)
    base_clf = CalibratedClassifierCV(SVC(kernel="rbf", C=6.0, gamma="scale", class_weight="balanced"), cv=3)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(base_clf, X_orig_sc, y_orig, cv=skf)
    acc = accuracy_score(y_orig, y_pred)
    print(f"\n-> ĐỘ CHÍNH XÁC (cross-validation 5-fold trên mẫu gốc): {acc*100:.2f}%\n")
    print(classification_report(y_orig, y_pred))

    print("Đang train mô hình cuối cùng trên toàn bộ dữ liệu...")
    final_scaler = StandardScaler()
    X_all_sc = final_scaler.fit_transform(X_all)
    final_model = CalibratedClassifierCV(SVC(kernel="rbf", C=6.0, gamma="scale", class_weight="balanced"), cv=3)
    final_model.fit(X_all_sc, y_all)

    os.makedirs("saved_models", exist_ok=True)
    with open(DYNAMIC_MODEL_PATH, "wb") as f:
        pickle.dump(final_model, f)
    with open(DYNAMIC_SCALER_PATH, "wb") as f:
        pickle.dump(final_scaler, f)
    with open(DYNAMIC_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"hand_count_map": hand_count_meta, "data_root": data_root}, f, ensure_ascii=False, indent=2)

    print(f"-> Đã lưu thành công {DYNAMIC_MODEL_PATH}, {DYNAMIC_SCALER_PATH} và {DYNAMIC_META_PATH}")


if __name__ == "__main__":
    main()