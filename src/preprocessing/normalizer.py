"""
Chuẩn hóa landmark cho CHỮ CÁI TĨNH.

LƯU Ý: định dạng đầu ra giữ NGUYÊN như bản cũ để static_model.pkl đã train
vẫn dùng được (126 chiều, model tĩnh chỉ dùng 63 chiều đầu = bàn tay thứ nhất).

Ký hiệu ĐỘNG KHÔNG dùng file này, vì chuẩn hóa theo cổ tay sẽ xóa mất quỹ đạo
di chuyển của bàn tay. Xem src/preprocessing/dynamic_features.py.
"""
import numpy as np


def extract_and_normalize_landmarks(multi_hand_landmarks):
    """
    - Đưa cổ tay (landmark 0) về gốc tọa độ.
    - Chia cho khoảng cách cổ tay -> khớp gốc ngón giữa (landmark 9) để khử scale.
    - Trả về vector cố định 126 chiều (2 bàn tay x 21 điểm x 3 trục).
    """
    vector_126 = np.zeros(126, dtype=np.float32)
    if not multi_hand_landmarks:
        return vector_126

    for hand_idx, hand_lms in enumerate(multi_hand_landmarks[:2]):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)
        pts -= pts[0]
        scale = float(np.linalg.norm(pts[9]))
        if scale < 1e-4:
            scale = 1.0
        vector_126[hand_idx * 63:(hand_idx + 1) * 63] = (pts / scale).ravel()

    return vector_126


def extract_static_vector(hand_landmarks):
    """Vector 63 chiều của MỘT bàn tay (dùng cho model tĩnh)."""
    return extract_and_normalize_landmarks([hand_landmarks])[:63]
