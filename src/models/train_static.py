"""
Train model CHỮ CÁI TĨNH (Random Forest).

Khác bản cũ: đánh giá bằng cách chia THEO THỜI GIAN (20% mẫu cuối của mỗi nhãn làm test,
không xáo trộn) vì các frame liên tiếp gần như giống hệt nhau; xáo trộn sẽ làm độ chính xác
cao giả tạo. Model cuối cùng được train lại trên TOÀN BỘ dữ liệu.

Chạy:  python src/models/train_static.py
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath("."))
from src.utils.helpers import STATIC_CSV_PATH, STATIC_MODEL_PATH, ensure_dir


def make_model():
    return RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)


def train_static():
    if not os.path.exists(STATIC_CSV_PATH):
        print(f"[Lỗi] Không tìm thấy file dữ liệu: {STATIC_CSV_PATH}")
        return

    df = pd.read_csv(STATIC_CSV_PATH)
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    counts = df["label"].value_counts().sort_index()
    print("Số mẫu mỗi nhãn:")
    print(counts.to_string())
    low = counts[counts < 100]
    if len(low):
        print(f"[Cảnh báo] Nhãn ít mẫu (<100): {list(low.index)}")

    idx = df.groupby("label").cumcount()
    n = df.groupby("label")["label"].transform("count")
    is_test = idx >= (0.8 * n)

    X, y = df[feat_cols].values, df["label"].values
    print("\nĐang đánh giá (chia theo thời gian)...")
    clf = make_model().fit(X[~is_test], y[~is_test])
    pred = clf.predict(X[is_test])
    print(f"-> ĐỘ CHÍNH XÁC (tập test theo thời gian): {accuracy_score(y[is_test], pred) * 100:.2f}%\n")
    print(classification_report(y[is_test], pred, zero_division=0))

    print("Đang train lại trên toàn bộ dữ liệu...")
    final = make_model().fit(X, y)
    ensure_dir(os.path.dirname(STATIC_MODEL_PATH))
    with open(STATIC_MODEL_PATH, "wb") as f:
        pickle.dump(final, f)
    print(f"-> Đã lưu mô hình tại: {STATIC_MODEL_PATH}")


if __name__ == "__main__":
    train_static()
