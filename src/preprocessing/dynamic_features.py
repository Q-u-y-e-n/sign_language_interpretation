"""
Trích xuất đặc trưng 469 chiều (357 chiều tay chính + 112 chiều tay phụ & quan hệ 2 bàn tay),
Bộ làm mượt điểm mốc 21 khớp (LandmarkSmoother) và Bộ phân loại lai (Model + Prototypes).
- Sử dụng đầu ngón út (khớp 20) để tách và nhận diện 5 dấu thanh (Sắc, Huyền, Hỏi, Ngã, Nặng).
- Phân tách hình học 2 tay dựa trên chuyển động CỦA CẢ HAI TAY (analyze_bimanual_motion):
  TEN_LA, VUI vs BAY_GIO, XIN_CHAO vs THOAI_MAI.

Các thay đổi so với bản cũ:
  * LandmarkSmoother: hệ số làm mượt tính RIÊNG cho từng khớp (ngón út cử động không bị trễ).
  * MotionSegmenter: kích hoạt/dừng theo cả tay 2; có tone_mode (ngưỡng dừng thấp, chờ lâu hơn)
    và ngưỡng bắt đầu bằng ngón út thấp hơn.
  * Số tay kỳ vọng chỉ là "phạt mềm" (HAND_MISMATCH_PEN) thay vì ép điểm về 0.
  * Thêm _count_flips (lọc nhiễu theo biên độ) và analyze_bimanual_motion.
  * analyze_trajectory dùng _count_flips cho flips_x / flips_y của ngón út.
  * Luật XIN_CHAO / THOAI_MAI dùng quan hệ 2 tay (các ngưỡng đặt ở đầu file để dễ chỉnh).
"""
import os
import glob
import json
import math
import pickle
import numpy as np

FRAME_DIM = 42
FULL_FRAME_DIM = 84
MIN_SEG_FRAMES = 4
START_THR = 0.028
STOP_THR = 0.015
DEFAULT_EXCLUDED_LABELS = {"TEN_KY_HIEU", "HEN"}

# --- Chế độ vẽ dấu thanh bằng ngón út ---
TONE_PINKY_START_THR = 0.020   # ngưỡng bắt đầu bằng tốc độ đầu ngón út (gốc: 0.022)
TONE_STOP_THR = 0.010          # ngưỡng dừng khi đang vẽ dấu (gốc: 0.015)
TONE_STOP_FRAMES = 6           # số khung đứng yên liên tiếp để kết thúc nét vẽ (gốc: 3)

# --- Số tay kỳ vọng: phạt mềm thay vì ép về 0 ---
HAND_MISMATCH_PEN = 0.05   # gần như loại, nhưng không ép tuyệt đối về 0

# --- Ngưỡng luật 2 tay (CHỈ LÀ VÍ DỤ BAN ĐẦU: hãy in `bi` ra để chỉnh theo dữ liệu thật) ---
XC_OSC_MIN = 2          # XIN_CHAO: số lần đổi hướng ngang tối thiểu (vẫy tay)
TM_DY_MIN = 0.02        # THOAI_MAI: độ hạ tay trung bình tối thiểu
TM_SPREAD_MIN = 0.04    # THOAI_MAI: độ tách ra giữa 2 tay tối thiểu


class LandmarkSmoother:
    """Bộ lọc làm mượt tọa độ 21 khớp bàn tay theo vận tốc thích nghi (riêng từng khớp)."""
    def __init__(self, min_alpha=0.45, max_alpha=0.92, speed_scale=22.0):
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.speed_scale = speed_scale
        self.prev_pts = None

    def reset(self):
        self.prev_pts = None

    def smooth(self, hand_landmarks):
        if hand_landmarks is None:
            self.prev_pts = None
            return None

        curr = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
        if self.prev_pts is None or self.prev_pts.shape != curr.shape:
            self.prev_pts = curr.copy()
        else:
            diffs = np.linalg.norm(curr[:, :2] - self.prev_pts[:, :2], axis=1)
            mean_spd = float(np.mean(diffs))
            alpha = min(self.max_alpha, self.min_alpha + mean_spd * self.speed_scale)
            self.prev_pts = alpha * curr + (1.0 - alpha) * self.prev_pts

        for i, lm in enumerate(hand_landmarks.landmark):
            lm.x = float(self.prev_pts[i, 0])
            lm.y = float(self.prev_pts[i, 1])
            lm.z = float(self.prev_pts[i, 2])
        return hand_landmarks


def landmarks_to_frame(hand_landmarks, aspect_ratio=1.0):
    if hand_landmarks is None:
        return np.full(FRAME_DIM, np.nan, dtype=np.float32)
    coords = []
    for lm in hand_landmarks.landmark:
        coords.append(lm.x * aspect_ratio)
        coords.append(lm.y)
    return np.array(coords, dtype=np.float32)


def fill_missing(frames):
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FRAME_DIM:
        return None
    valid_mask = (~np.isnan(arr[:, 0])) & (np.abs(arr[:, 0]) + np.abs(arr[:, 1]) > 1e-4)
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return None
    if len(valid_indices) == 1:
        arr[:] = arr[valid_indices[0]]
        return arr

    first_valid = valid_indices[0]
    last_valid = valid_indices[-1]
    arr[:first_valid] = arr[first_valid]
    arr[last_valid + 1:] = arr[last_valid]

    for dim in range(FRAME_DIM):
        series = arr[:, dim]
        nans = np.isnan(series) | (~valid_mask)
        if np.any(nans):
            x = np.where(~nans)[0]
            y = series[~nans]
            series[nans] = np.interp(np.where(nans)[0], x, y)
            arr[:, dim] = series
    return arr


def trim_segment(seq, speed_thr=0.010):
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) <= MIN_SEG_FRAMES:
        return seq

    wrist = seq[:, :2]
    idx_tip = seq[:, 16:18]
    pinky_tip = seq[:, 40:42]
    diffs_w = np.diff(wrist, axis=0)
    diffs_i = np.diff(idx_tip, axis=0)
    diffs_p = np.diff(pinky_tip, axis=0)
    speeds = np.maximum(
        np.hypot(diffs_w[:, 0], diffs_w[:, 1]),
        np.maximum(np.hypot(diffs_i[:, 0], diffs_i[:, 1]), np.hypot(diffs_p[:, 0], diffs_p[:, 1]))
    )

    active = np.where(speeds > speed_thr)[0]
    if len(active) == 0:
        return seq

    start = max(0, active[0] - 2)
    end = min(len(seq), active[-1] + 3)
    trimmed = seq[start:end]
    return trimmed if len(trimmed) >= MIN_SEG_FRAMES else seq


def _finger_curls_from_frame(f):
    wx, wy = f[0], f[1]
    mx, my = f[18], f[19]
    hand_size = max(math.hypot(mx - wx, my - wy), 1e-4)

    curls = []
    d_thumb = math.hypot(f[8] - f[34], f[9] - f[35]) / hand_size
    curls.append(d_thumb)
    for tip_idx in (8, 12, 16, 20):
        tx, ty = f[tip_idx * 2], f[tip_idx * 2 + 1]
        curls.append(math.hypot(tx - wx, ty - wy) / hand_size)
    return curls


def _single_hand_features(seq):
    seq = np.asarray(seq, dtype=np.float32)
    n_frames = len(seq)
    feats = []

    wrist = seq[:, :2]
    w_delta = wrist[-1] - wrist[0]
    w_disp = float(np.hypot(w_delta[0], w_delta[1]))
    diffs = np.diff(wrist, axis=0)
    speeds = np.hypot(diffs[:, 0], diffs[:, 1])
    w_dist = float(np.sum(speeds))
    feats.extend([w_delta[0], w_delta[1], w_disp, w_dist,
                  float(np.mean(speeds)), float(np.std(speeds)), float(np.max(speeds))])

    idx_tip = seq[:, 16:18]
    idx_delta = idx_tip[-1] - idx_tip[0]
    idx_disp = float(np.hypot(idx_delta[0], idx_delta[1]))
    idx_diff = np.diff(idx_tip, axis=0)
    idx_speeds = np.hypot(idx_diff[:, 0], idx_diff[:, 1])
    feats.extend([idx_delta[0], idx_delta[1], idx_disp, float(np.mean(idx_speeds)), float(np.sum(idx_speeds))])

    indices = np.linspace(0, n_frames - 1, 5, dtype=int)
    for idx in indices:
        f = seq[idx].copy()
        wx, wy = f[0], f[1]
        hand_size = max(math.hypot(f[18] - wx, f[19] - wy), 1e-4)
        f[0::2] = (f[0::2] - wx) / hand_size
        f[1::2] = (f[1::2] - wy) / hand_size
        feats.extend(f)

    for i in range(21):
        pt = seq[:, i*2 : i*2+2]
        d_pt = np.diff(pt, axis=0)
        s_pt = np.hypot(d_pt[:, 0], d_pt[:, 1])
        feats.extend([
            float(np.mean(s_pt)),
            float(np.std(s_pt)),
            float(np.max(s_pt)),
            float(pt[-1, 0] - pt[0, 0]),
            float(pt[-1, 1] - pt[0, 1])
        ])

    for idx in (0, n_frames // 2, n_frames - 1):
        feats.extend(_finger_curls_from_frame(seq[idx]))

    w_straight = w_disp / (w_dist + 1e-6)
    i_straight = idx_disp / (float(np.sum(idx_speeds)) + 1e-6)
    feats.extend([
        float(wrist[0, 0]), float(wrist[0, 1]),
        float(wrist[-1, 0]), float(wrist[-1, 1]),
        float(np.mean(wrist[:, 0])), float(np.mean(wrist[:, 1])),
        float(idx_tip[0, 0]), float(idx_tip[0, 1]),
        float(idx_tip[-1, 0]), float(idx_tip[-1, 1]),
        float(np.mean(idx_tip[:, 0])), float(np.mean(idx_tip[:, 1])),
        w_straight,
        i_straight,
        float(n_frames) / 30.0,
    ])

    return np.array(feats, dtype=np.float32)


def sequence_features(seq, seq_h2=None):
    f1 = _single_hand_features(seq)
    if seq_h2 is None or len(seq_h2) < 2:
        return np.concatenate([f1, np.zeros(112, dtype=np.float32)])

    s1 = np.asarray(seq, dtype=np.float32)
    s2 = np.asarray(seq_h2, dtype=np.float32)
    if len(s2) != len(s1):
        idx_map = np.linspace(0, len(s2) - 1, len(s1)).astype(int)
        s2 = s2[idx_map]

    n_frames = len(s2)
    f2 = []

    w2 = s2[:, :2]
    w2_delta = w2[-1] - w2[0]
    w2_disp = float(np.hypot(w2_delta[0], w2_delta[1]))
    d2 = np.diff(w2, axis=0)
    sp2 = np.hypot(d2[:, 0], d2[:, 1])
    w2_dist = float(np.sum(sp2))
    f2.extend([w2_delta[0], w2_delta[1], w2_disp, w2_dist,
               float(np.mean(sp2)), float(np.std(sp2)), float(np.max(sp2))])

    i2 = s2[:, 16:18]
    i2_delta = i2[-1] - i2[0]
    i2_disp = float(np.hypot(i2_delta[0], i2_delta[1]))
    id2 = np.diff(i2, axis=0)
    isp2 = np.hypot(id2[:, 0], id2[:, 1])
    f2.extend([i2_delta[0], i2_delta[1], i2_disp, float(np.mean(isp2)), float(np.sum(isp2))])

    for idx in (0, n_frames - 1):
        frame_cp = s2[idx].copy()
        wx, wy = frame_cp[0], frame_cp[1]
        hs = max(math.hypot(frame_cp[18] - wx, frame_cp[19] - wy), 1e-4)
        frame_cp[0::2] = (frame_cp[0::2] - wx) / hs
        frame_cp[1::2] = (frame_cp[1::2] - wy) / hs
        f2.extend(frame_cp)

    w1 = s1[:, :2]
    i1 = s1[:, 16:18]
    wrist_dists = np.hypot(w1[:, 0] - w2[:, 0], w1[:, 1] - w2[:, 1])
    idx_dists = np.hypot(i1[:, 0] - i2[:, 0], i1[:, 1] - i2[:, 1])
    rel_dx = w2[:, 0] - w1[:, 0]
    rel_dy = w2[:, 1] - w1[:, 1]

    f2.extend([
        1.0,
        float(wrist_dists[0]), float(wrist_dists[-1]),
        float(np.mean(wrist_dists)), float(np.min(wrist_dists)), float(np.max(wrist_dists)),
        float(wrist_dists[-1] - wrist_dists[0]),
        float(idx_dists[0]), float(idx_dists[-1]),
        float(np.mean(idx_dists)), float(np.min(idx_dists)),
        float(rel_dx[0]), float(rel_dx[-1]),
        float(rel_dy[0]), float(rel_dy[-1]),
        float(np.mean(np.abs(rel_dy))),
    ])

    return np.concatenate([f1, np.array(f2, dtype=np.float32)])


def augment_sequence(seq, rng):
    seq = np.asarray(seq, dtype=np.float32).copy()
    n = len(seq)
    cols = seq.shape[1]

    speed_factor = rng.uniform(0.90, 1.10)
    new_n = max(8, int(round(n * speed_factor)))
    orig_idx = np.linspace(0, n - 1, n)
    new_idx = np.linspace(0, n - 1, new_n)
    resampled = np.empty((new_n, cols), dtype=np.float32)
    for d in range(cols):
        resampled[:, d] = np.interp(new_idx, orig_idx, seq[:, d])

    angle = rng.uniform(-0.06, 0.06)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for offset in (0, 42):
        if offset + 42 <= cols:
            sub = resampled[:, offset:offset + 42]
            cx = float(np.mean(sub[:, 0::2]))
            cy = float(np.mean(sub[:, 1::2]))
            for i in range(0, 42, 2):
                x = sub[:, i]
                y = sub[:, i + 1]
                sub[:, i] = (x - cx) * cos_a - (y - cy) * sin_a + cx
                sub[:, i + 1] = (x - cx) * sin_a + (y - cy) * cos_a + cy

    shift_x = rng.uniform(-0.025, 0.025)
    shift_y = rng.uniform(-0.025, 0.025)
    resampled[:, 0::2] += shift_x
    resampled[:, 1::2] += shift_y

    noise = rng.normal(0.0, 0.002, resampled.shape).astype(np.float32)
    resampled += noise

    return resampled


def _extract_dict_sequence(obj, detected_hands=1):
    if "hands" in obj:
        try:
            detected_hands = int(obj["hands"])
        except Exception:
            pass
    for key in ("frames", "landmarks", "sequence", "data", "keypoints", "X"):
        if key in obj and obj[key] is not None:
            return obj[key], detected_hands
    for v in obj.values():
        if isinstance(v, (np.ndarray, list)) and len(v) > 0:
            return v, detected_hands
    return None, detected_hands


def _normalize_raw_seq_array(arr, detected_hands=1):
    if arr is None:
        return None, detected_hands

    if isinstance(arr, dict):
        seq_val, detected_hands = _extract_dict_sequence(arr, detected_hands)
        return _normalize_raw_seq_array(seq_val, detected_hands)

    if isinstance(arr, np.ndarray) and arr.ndim == 0:
        item = arr.item()
        if isinstance(item, dict):
            seq_val, detected_hands = _extract_dict_sequence(item, detected_hands)
            return _normalize_raw_seq_array(seq_val, detected_hands)
        return None, detected_hands

    try:
        arr = np.asarray(arr, dtype=np.float32)
    except Exception:
        return None, detected_hands

    if arr.ndim == 4:
        if arr.shape[1] == 2 and arr.shape[2] == 21 and arr.shape[3] >= 2:
            arr = arr[:, :, :, :2].reshape((arr.shape[0], 84))
        elif arr.shape[0] == 2 and arr.shape[2] == 21 and arr.shape[3] >= 2:
            arr = np.transpose(arr[:, :, :, :2], (1, 0, 2, 3)).reshape((arr.shape[1], 84))
    elif arr.ndim == 3:
        if arr.shape[1] in (21, 42) and arr.shape[2] >= 2:
            arr = arr[:, :, :2].reshape((arr.shape[0], arr.shape[1] * 2))

    if arr.ndim == 2:
        cols = arr.shape[1]
        if cols == 63:
            arr = np.stack([arr[:, 0:63:3], arr[:, 1:63:3]], axis=-1).reshape((arr.shape[0], 42))
        elif cols == 126:
            h1 = np.stack([arr[:, 0:63:3], arr[:, 1:63:3]], axis=-1).reshape((arr.shape[0], 42))
            h2 = np.stack([arr[:, 63:126:3], arr[:, 64:126:3]], axis=-1).reshape((arr.shape[0], 42))
            arr = np.concatenate([h1, h2], axis=1)
        elif cols > 126:
            tail126 = arr[:, -126:]
            h1 = np.stack([tail126[:, 0:63:3], tail126[:, 1:63:3]], axis=-1).reshape((arr.shape[0], 42))
            h2 = np.stack([tail126[:, 63:126:3], tail126[:, 64:126:3]], axis=-1).reshape((arr.shape[0], 42))
            arr = np.concatenate([h1, h2], axis=1)

    if arr.ndim != 2 or arr.shape[1] < FRAME_DIM or len(arr) < 3:
        return None, 1

    if arr.shape[1] >= 84:
        hand1 = arr[:, :42]
        hand2 = arr[:, 42:84]
        valid_h1 = (~np.isnan(hand1[:, 0])) & (np.abs(hand1[:, 0]) + np.abs(hand1[:, 1]) > 1e-4)
        valid_h2 = (~np.isnan(hand2[:, 0])) & (np.abs(hand2[:, 0]) + np.abs(hand2[:, 1]) > 1e-4)

        r1 = float(np.mean(valid_h1))
        r2 = float(np.mean(valid_h2))

        if r1 >= 0.30 and r2 >= 0.30:
            detected_hands = 2
            return arr[:, :84].astype(np.float32), detected_hands
        elif r2 > r1 and r1 < 0.25:
            detected_hands = 1
            return hand2.astype(np.float32), detected_hands
        else:
            detected_hands = 1
            return hand1.astype(np.float32), detected_hands

    return arr[:, :FRAME_DIM].astype(np.float32), 1


def load_sequence_with_hand_info(fpath):
    if not os.path.isfile(fpath):
        return None, 1
    ext = os.path.splitext(fpath)[1].lower()
    detected_hands = 1
    try:
        if ext == ".npy":
            arr = np.load(fpath, allow_pickle=True)
            return _normalize_raw_seq_array(arr, detected_hands)
        elif ext == ".npz":
            with np.load(fpath, allow_pickle=True) as zf:
                first_key = zf.files[0]
                return _normalize_raw_seq_array(zf[first_key], detected_hands)
        elif ext == ".pkl":
            with open(fpath, "rb") as f:
                obj = pickle.load(f)
            return _normalize_raw_seq_array(obj, detected_hands)
        elif ext == ".csv":
            arr = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
            return _normalize_raw_seq_array(arr, detected_hands)
        elif ext == ".json":
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return _normalize_raw_seq_array(data, detected_hands)
    except Exception:
        return None, 1
    return None, 1


def find_dynamic_data_dir():
    candidate_roots = [
        os.path.join("data", "processed", "dynamic_data"),
        os.path.join("data", "processed", "dynamic"),
        os.path.join("data", "dynamic"),
        os.path.join("data", "dynamic_data"),
        os.path.join("dataset", "dynamic"),
    ]
    for r in candidate_roots:
        if os.path.isdir(r):
            return r

    known_dynamic_names = {
        "XIN_CHAO", "TAM_BIET", "BUON", "HANH_PHUC", "CAM_THAY",
        "XIN_LOI", "CAM_ON", "SAC", "HUYEN", "HOI", "NGA", "NANG",
    }
    ignore_dirs = {"venv", ".venv", "__pycache__", ".git", "saved_models", "src", "node_modules"}

    for root, dirs, _ in os.walk("."):
        dirs[:] = [d for d in dirs if d not in ignore_dirs and "static" not in d.lower()]
        upper_dirs = {d.strip().upper() for d in dirs}
        if len(upper_dirs & known_dynamic_names) >= 2:
            return os.path.normpath(root)
    return None


def build_dynamic_prototypes(scaler=None, exclude_labels=None, data_root=None):
    exclude = DEFAULT_EXCLUDED_LABELS | {str(x).strip().upper() for x in (exclude_labels or [])}
    data_root = data_root or find_dynamic_data_dir()
    if data_root is None or not os.path.isdir(data_root):
        return {}

    prototypes = {}
    expected_dim = getattr(scaler, "n_features_in_", 469) if scaler is not None else 469

    for entry in sorted(os.listdir(data_root)):
        label_dir = os.path.join(data_root, entry)
        if not os.path.isdir(label_dir):
            continue
        lbl = entry.strip().upper()
        if lbl in exclude:
            continue

        sample_vecs = []
        hand_votes = []
        for fpath in glob.glob(os.path.join(label_dir, "*")):
            raw_seq, n_hands = load_sequence_with_hand_info(fpath)
            if raw_seq is None:
                continue
            hand_votes.append(n_hands)
            feat = finalize_segment(raw_seq)
            if feat is None:
                continue
            feat = feat[:expected_dim]
            if scaler is not None:
                feat = scaler.transform([feat])[0]
            norm = float(np.linalg.norm(feat))
            if norm > 1e-6:
                sample_vecs.append((feat / norm).astype(np.float32))

        if sample_vecs:
            mat = np.vstack(sample_vecs)
            centroid = np.mean(mat, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-6:
                centroid = centroid / c_norm

            inferred_hands = 2 if (hand_votes and (sum(1 for h in hand_votes if h >= 2) / len(hand_votes)) >= 0.40) else 1
            prototypes[lbl] = {
                "samples": mat,
                "centroid": centroid.astype(np.float32),
                "count": len(sample_vecs),
                "hands": inferred_hands,
            }

    return prototypes


class MotionSegmenter:
    def __init__(self):
        self.start_thr = START_THR
        self.stop_thr = STOP_THR
        self.pinky_start_thr = TONE_PINKY_START_THR
        self.tone_stop_thr = TONE_STOP_THR
        self.tone_stop_frames = TONE_STOP_FRAMES
        self.seg = []
        self.seg_h2 = []
        self.recording = False
        self.tone_mode = False
        self.speed = 0.0
        self.wrist_speed = 0.0
        self.index_speed = 0.0
        self.pinky_speed = 0.0
        self.h2_speed = 0.0
        self.prev_pt = None
        self.prev_w2 = None
        self.stop_counter = 0
        self.required_stop_frames = 3

    def reset(self):
        self.seg.clear()
        self.seg_h2.clear()
        self.recording = False
        self.tone_mode = False
        self.speed = 0.0
        self.wrist_speed = 0.0
        self.index_speed = 0.0
        self.pinky_speed = 0.0
        self.h2_speed = 0.0
        self.prev_pt = None
        self.prev_w2 = None
        self.stop_counter = 0

    def update(self, frame42, frame42_h2=None, allow_start=True, allow_pinky_start=False):
        if frame42_h2 is None:
            frame42_h2 = np.full(FRAME_DIM, np.nan, dtype=np.float32)

        if np.isnan(frame42[0]):
            if self.recording:
                self.seg.append(frame42)
                self.seg_h2.append(frame42_h2)
            self.prev_pt = None
            self.prev_w2 = None
            self.speed = 0.0
            self.wrist_speed = 0.0
            self.index_speed = 0.0
            self.pinky_speed = 0.0
            self.h2_speed = 0.0
            return None, None

        wrist = (float(frame42[0]), float(frame42[1]))
        idx_tip = (float(frame42[16]), float(frame42[17]))
        pinky_tip = (float(frame42[40]), float(frame42[41]))

        if self.prev_pt is not None:
            self.wrist_speed = math.hypot(wrist[0] - self.prev_pt[0][0], wrist[1] - self.prev_pt[0][1])
            self.index_speed = math.hypot(idx_tip[0] - self.prev_pt[1][0], idx_tip[1] - self.prev_pt[1][1])
            self.pinky_speed = math.hypot(pinky_tip[0] - self.prev_pt[2][0], pinky_tip[1] - self.prev_pt[2][1])
            self.speed = max(self.wrist_speed, self.index_speed, self.pinky_speed)
        else:
            self.wrist_speed = 0.0
            self.index_speed = 0.0
            self.pinky_speed = 0.0
            self.speed = 0.0
        self.prev_pt = (wrist, idx_tip, pinky_tip)

        # Tốc độ cổ tay của tay phụ (cử chỉ 2 tay mà tay 2 mới là tay chuyển động)
        h2_speed = 0.0
        if not np.isnan(frame42_h2[0]):
            w2 = (float(frame42_h2[0]), float(frame42_h2[1]))
            if self.prev_w2 is not None:
                h2_speed = math.hypot(w2[0] - self.prev_w2[0], w2[1] - self.prev_w2[1])
            self.prev_w2 = w2
        else:
            self.prev_w2 = None
        self.h2_speed = h2_speed
        self.speed = max(self.speed, h2_speed)

        # Từ động kích hoạt theo cổ tay của 1 trong 2 tay;
        # vẽ dấu thanh kích hoạt theo đầu ngón út (ngưỡng thấp hơn).
        should_trigger = (
            (max(self.wrist_speed, h2_speed) > self.start_thr)
            or (allow_pinky_start and self.pinky_speed > self.pinky_start_thr)
        )

        if not self.recording:
            if allow_start and should_trigger:
                self.recording = True
                self.seg.append(frame42)
                self.seg_h2.append(frame42_h2)
                self.stop_counter = 0
            return None, None
        else:
            self.seg.append(frame42)
            self.seg_h2.append(frame42_h2)

            stop_thr = self.tone_stop_thr if self.tone_mode else self.stop_thr
            need = self.tone_stop_frames if self.tone_mode else self.required_stop_frames
            if self.speed < stop_thr:
                self.stop_counter += 1
            else:
                self.stop_counter = 0

            if self.stop_counter >= need:
                if len(self.seg) >= MIN_SEG_FRAMES:
                    finished = list(self.seg)
                    finished_h2 = list(self.seg_h2)
                    self.reset()
                    return finished, finished_h2
                else:
                    self.reset()
                    return None, None
            return None, None


def _count_flips(series, min_amp=0.015):
    """Đếm số lần đổi hướng có biên độ tối thiểu (lọc nhiễu nhỏ)."""
    series = np.asarray(series, dtype=np.float32)
    if len(series) < 2:
        return 0
    flips, direction, anchor = 0, 0, float(series[0])
    for v in series[1:]:
        v = float(v)
        d = v - anchor
        if abs(d) >= min_amp:
            nd = 1 if d > 0 else -1
            if direction != 0 and nd != direction:
                flips += 1
            direction, anchor = nd, v
    return flips


def analyze_trajectory(seg):
    """Phân tích quỹ đạo cổ tay, ngón trỏ và ĐẦU NGÓN ÚT (khớp 20) cho 5 dấu thanh."""
    filled = fill_missing(seg)
    if filled is None or len(filled) < 3:
        return None
    seq = trim_segment(filled)

    wrist = seq[:, :2]
    idx = seq[:, 16:18]
    pinky = seq[:, 40:42]

    # Quỹ đạo đầu ngón út (dùng để nhận diện Sắc, Huyền, Hỏi, Ngã, Nặng)
    p_dx = float(pinky[-1, 0] - pinky[0, 0])
    p_dy = float(pinky[-1, 1] - pinky[0, 1])
    p_disp = float(math.hypot(p_dx, p_dy))
    p_diffs = np.diff(pinky, axis=0)
    p_dist = float(np.sum(np.hypot(p_diffs[:, 0], p_diffs[:, 1]))) + 1e-6
    p_straight = p_disp / p_dist

    span_x = float(np.max(pinky[:, 0]) - np.min(pinky[:, 0]))
    span_y = float(np.max(pinky[:, 1]) - np.min(pinky[:, 1]))

    lowest_y = float(np.max(pinky[:, 1]))
    hook_up = lowest_y - float(pinky[-1, 1])
    drop_down = lowest_y - float(pinky[0, 1])

    # Đếm đổi hướng có biên độ tối thiểu (không đếm nhiễu)
    flips_x = _count_flips(pinky[:, 0], min_amp=0.006)
    flips_y = _count_flips(pinky[:, 1], min_amp=0.006)

    # Quỹ đạo ngón trỏ và cổ tay (dùng cho từ động)
    i_dx = float(idx[-1, 0] - idx[0, 0])
    i_dy = float(idx[-1, 1] - idx[0, 1])
    i_disp = float(math.hypot(i_dx, i_dy))

    w_dx = float(wrist[-1, 0] - wrist[0, 0])
    w_dy = float(wrist[-1, 1] - wrist[0, 1])
    w_disp = float(math.hypot(w_dx, w_dy))
    w_diffs = np.diff(wrist, axis=0)
    w_dist = float(np.sum(np.hypot(w_diffs[:, 0], w_diffs[:, 1]))) + 1e-6
    w_straight = w_disp / w_dist

    return {
        "p_dx": p_dx,
        "p_dy": p_dy,
        "p_disp": p_disp,
        "p_dist": p_dist,
        "p_straight": p_straight,
        "i_dx": i_dx,
        "i_dy": i_dy,
        "i_disp": i_disp,
        "w_dx": w_dx,
        "w_dy": w_dy,
        "w_disp": w_disp,
        "w_dist": w_dist,
        "w_straight": w_straight,
        "span_x": span_x,
        "span_y": span_y,
        "hook_up": hook_up,
        "drop_down": drop_down,
        "flips_x": flips_x,
        "flips_y": flips_y,
        "start_y": float(wrist[0, 1]),
        "mean_y": float(np.mean(wrist[:, 1])),
        "end_y": float(wrist[-1, 1]),
    }


def analyze_bimanual_motion(seg1, seg2):
    """Phân tích chuyển động của CẢ HAI tay (a = tay trái trong ảnh, b = tay phải trong ảnh)."""
    if seg1 is None or seg2 is None:
        return None
    a, b = fill_missing(seg1), fill_missing(seg2)
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n < 3:
        return None
    a, b = a[:n], b[:n]
    if a[0, 0] > b[0, 0]:
        a, b = b, a

    wl, wr = a[:, :2], b[:, :2]
    dl, dr = wl[-1] - wl[0], wr[-1] - wr[0]
    gap = wr[:, 0] - wl[:, 0]
    return {
        "dyl": float(dl[1]), "dyr": float(dr[1]),
        "dxl": float(dl[0]), "dxr": float(dr[0]),
        "mean_dy": float((dl[1] + dr[1]) / 2),
        "spread": float(gap[-1] - gap[0]),            # > 0: hai tay tách ra, < 0: khép lại
        "mirror": bool(dl[0] * dr[0] < 0),            # đối xứng gương
        "same_dir": bool(dl[0] * dr[0] > 0 and dl[1] * dr[1] > 0),
        "mean_y": float(np.mean((wl[:, 1] + wr[:, 1]) / 2)),
        "osc_x": _count_flips(wl[:, 0]) + _count_flips(wr[:, 0]),
        "osc_y": _count_flips(wl[:, 1]) + _count_flips(wr[:, 1]),
    }


def analyze_handshape_and_bimanual(seg_raw_hands):
    if not seg_raw_hands:
        return None

    ext_counts = []
    pinky_pointing_flags = []
    inverted_mn_frames = 0
    two_hand_dists = []
    two_hand_idx_dists = []

    for hands_in_frame in seg_raw_hands:
        if not hands_in_frame:
            continue
        lm = hands_in_frame[0].landmark
        wrist = lm[0]

        down_cnt = sum(1 for mcp_i, tip_i in ((5, 8), (9, 12), (13, 16)) if lm[tip_i].y > lm[mcp_i].y + 0.035)
        if down_cnt >= 2:
            inverted_mn_frames += 1

        # Kiểm tra ngón út duỗi (khớp 20 so với 18) và các ngón trỏ/giữa/áp út gập
        d_pinky_tip = math.hypot(lm[20].x - wrist.x, lm[20].y - wrist.y)
        d_pinky_pip = math.hypot(lm[18].x - wrist.x, lm[18].y - wrist.y)
        pinky_extended = d_pinky_tip > d_pinky_pip * 1.12

        other_curled = 0
        cnt = 1 if pinky_extended else 0
        for tip, pip in ((8, 6), (12, 10), (16, 14)):
            d_tip = math.hypot(lm[tip].x - wrist.x, lm[tip].y - wrist.y)
            d_pip = math.hypot(lm[pip].x - wrist.x, lm[pip].y - wrist.y)
            if d_tip > d_pip * 1.14:
                cnt += 1
            else:
                other_curled += 1

        d_thumb_tip = math.hypot(lm[4].x - lm[17].x, lm[4].y - lm[17].y)
        d_thumb_ip = math.hypot(lm[3].x - lm[17].x, lm[3].y - lm[17].y)
        if d_thumb_tip > d_thumb_ip * 1.15:
            cnt += 1
        ext_counts.append(cnt)

        is_pinky_pt = bool(pinky_extended and other_curled >= 2)
        pinky_pointing_flags.append(is_pinky_pt)

        if len(hands_in_frame) >= 2:
            w1 = hands_in_frame[0].landmark[0]
            w2 = hands_in_frame[1].landmark[0]
            two_hand_dists.append(math.hypot(w1.x - w2.x, w1.y - w2.y))
            i1 = hands_in_frame[0].landmark[8]
            i2 = hands_in_frame[1].landmark[8]
            two_hand_idx_dists.append(math.hypot(i1.x - i2.x, i1.y - i2.y))

    valid_frames = max(len(pinky_pointing_flags), 1)
    avg_ext_fingers = float(np.mean(ext_counts)) if ext_counts else 2.5
    pinky_ratio = sum(1 for f in pinky_pointing_flags if f) / valid_frames
    is_pinky_pointing = (pinky_ratio >= 0.40) and (avg_ext_fingers <= 2.5)
    is_inverted_mn_seg = (inverted_mn_frames / valid_frames) >= 0.30

    dist_delta = 0.0
    min_idx_dist = 1.0
    if len(two_hand_dists) >= 2:
        dist_delta = float(two_hand_dists[-1] - two_hand_dists[0])
    if two_hand_idx_dists:
        min_idx_dist = float(np.min(two_hand_idx_dists))

    return {
        "avg_ext_fingers": avg_ext_fingers,
        "is_pinky_pointing": is_pinky_pointing,
        "is_inverted_mn_seg": is_inverted_mn_seg,
        "pinky_ratio": pinky_ratio,
        "dist_delta": dist_delta,
        "min_idx_dist": min_idx_dist,
        "bi": None,   # app_gui sẽ gán kết quả analyze_bimanual_motion vào đây
    }


def _compute_proto_proba(q, proto_dict):
    if not proto_dict:
        return {}
    raw_sims = {}
    for lbl, pdata in proto_dict.items():
        sims = pdata["samples"] @ q
        k = min(5, len(sims))
        top_k_sim = float(np.mean(np.sort(sims)[-k:]))
        c_sim = float(np.dot(pdata["centroid"], q))
        raw_sims[lbl] = 0.75 * top_k_sim + 0.25 * c_sim

    max_s = max(raw_sims.values())
    exp_s = {k: math.exp((v - max_s) / 0.14) for k, v in raw_sims.items()}
    sum_e = sum(exp_s.values())
    if sum_e <= 0:
        return {}
    return {k: v / sum_e for k, v in exp_s.items()}


def predict_dynamic_scores(
    model, scaler, feat_vec, traj, had_two_hands,
    hand_count_map=None, mark_labels=None,
    hand_meta=None, prototypes=None,
    user_prototypes=None, prior_weights=None
):
    hand_count_map = hand_count_map or {}
    mark_labels = mark_labels or {'SAC', 'HUYEN', 'HOI', 'NGA', 'NANG'}
    prior_weights = prior_weights or {}

    vec_scaled = scaler.transform([feat_vec])[0]
    model_proba = {}
    if model is not None:
        raw_proba = model.predict_proba([vec_scaled])[0]
        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "estimator"):
            classes = model.estimator.classes_
        for idx, cls in enumerate(classes):
            c_name = str(cls).strip().upper()
            if c_name not in DEFAULT_EXCLUDED_LABELS:
                model_proba[c_name] = float(raw_proba[idx])

    proto_proba = {}
    user_proto_proba = {}
    norm = float(np.linalg.norm(vec_scaled))
    if norm > 1e-6:
        q = vec_scaled / norm
        proto_proba = _compute_proto_proba(q, prototypes)
        user_proto_proba = _compute_proto_proba(q, user_prototypes)

    all_labels = (set(model_proba.keys()) | set(proto_proba.keys()) | set(user_proto_proba.keys())) - DEFAULT_EXCLUDED_LABELS
    scores = {}
    bi = (hand_meta or {}).get("bi") if had_two_hands else None

    for lbl in all_labels:
        # Số tay kỳ vọng: phạt mềm thay vì ép điểm về 0
        expected_hands = hand_count_map.get(lbl, None)
        hand_pen = 1.0
        if had_two_hands:
            if expected_hands == 1 and lbl != "REST":
                hand_pen = HAND_MISMATCH_PEN
        else:
            if expected_hands == 2:
                hand_pen = HAND_MISMATCH_PEN

        p_m = model_proba.get(lbl, None)
        p_p = proto_proba.get(lbl, None)
        p_u = user_proto_proba.get(lbl, None)

        if p_m is not None and p_p is not None:
            p = 0.65 * p_m + 0.35 * p_p
        elif p_p is not None:
            p = p_p
        else:
            p = p_m if p_m is not None else 0.0

        if p_u is not None:
            p = 0.78 * p + 0.22 * p_u

        if lbl in prior_weights:
            p *= prior_weights[lbl]

        p *= hand_pen

        # Phân tách các nhãn 2 tay dựa trên hình học thực tế của 2 bàn tay
        if had_two_hands and hand_meta is not None and traj is not None:
            min_idx_dist = hand_meta.get("min_idx_dist", 1.0)
            if lbl == "TEN_LA":
                if min_idx_dist < 0.14:
                    p *= 1.50
            elif lbl == "XIN_CHAO":
                if bi is not None:
                    p *= 1.50 if bi["osc_x"] >= XC_OSC_MIN else 0.70
            elif lbl == "THOAI_MAI":
                if bi is not None:
                    if bi["mean_dy"] > TM_DY_MIN or bi["spread"] > TM_SPREAD_MIN:
                        p *= 1.50
                    else:
                        p *= 0.70
            elif lbl == "VUI":
                if traj["w_dy"] < -0.012 or traj["i_dy"] < -0.015:
                    p *= 1.45
            elif lbl == "BAY_GIO":
                if traj["w_dy"] < -0.020:
                    p *= 0.55

        # Chấm điểm 5 dấu thanh theo quỹ đạo ĐẦU NGÓN ÚT (p_dx, p_dy, hook_up, span_x)
        if lbl in mark_labels:
            if hand_meta is not None and not hand_meta.get("is_pinky_pointing", False):
                p *= 0.08
            if traj is not None:
                if lbl == "SAC":
                    p *= 1.50 if traj["p_dy"] < -0.010 else 0.25
                elif lbl == "HUYEN":
                    p *= 1.50 if traj["p_dy"] > 0.012 else 0.25
                elif lbl == "HOI":
                    if traj["hook_up"] >= 0.009 and traj["drop_down"] >= 0.011:
                        p *= 1.70
                    elif traj["p_straight"] > 0.85:
                        p *= 0.30
                    else:
                        p *= 0.70
                elif lbl == "NGA":
                    if traj["span_x"] >= 0.030 and (traj["flips_x"] >= 1 or traj["flips_y"] >= 1):
                        p *= 1.70
                    elif traj["p_straight"] > 0.92:
                        p *= 0.30
                elif lbl == "NANG":
                    if traj["p_dy"] >= 0.016 and abs(traj["p_dx"]) < 0.060 and traj["w_disp"] < 0.10:
                        p *= 1.60
                    else:
                        p *= 0.15

        scores[lbl] = p

    total = sum(scores.values())
    if total > 0:
        for k in scores:
            scores[k] /= total

    return scores, vec_scaled


def classify_segment_with_trajectory(
    model, scaler, feat_vec, traj, had_two_hands,
    hand_count_map=None, mark_labels=None,
    hand_meta=None, prototypes=None,
    user_prototypes=None, prior_weights=None
):
    scores, vec_scaled = predict_dynamic_scores(
        model, scaler, feat_vec, traj, had_two_hands,
        hand_count_map=hand_count_map,
        mark_labels=mark_labels,
        hand_meta=hand_meta,
        prototypes=prototypes,
        user_prototypes=user_prototypes,
        prior_weights=prior_weights,
    )
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top1_label, top1_conf = ranked[0]
    top2_label, top2_conf = ranked[1] if len(ranked) > 1 else ("", 0.0)
    return top1_label, top1_conf, top2_label, top2_conf, vec_scaled


def finalize_segment(seg, seg_h2=None):
    arr = np.asarray(seg, dtype=np.float32)
    h2_raw = seg_h2
    if arr.ndim == 2 and arr.shape[1] >= 84:
        h2_raw = arr[:, 42:84]
        arr = arr[:, :42]

    filled = fill_missing(arr)
    if filled is None:
        return None
    trimmed = trim_segment(filled)
    if len(trimmed) < MIN_SEG_FRAMES:
        return None
    if len(trimmed) < 8:
        pad = np.repeat(trimmed[-1:], 8 - len(trimmed), axis=0)
        trimmed = np.vstack([trimmed, pad])

    filled_h2 = None
    if h2_raw is not None:
        f2 = fill_missing(h2_raw)
        if f2 is not None and len(f2) >= 2:
            filled_h2 = f2

    return sequence_features(trimmed, seq_h2=filled_h2)


def classify_segment(model, scaler, feat_vec):
    vec = scaler.transform([feat_vec])
    proba = model.predict_proba(vec)[0]
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "estimator"):
        classes = model.estimator.classes_

    k_sorted = np.argsort(proba)[::-1]
    top1_label = classes[k_sorted[0]]
    top1_conf = float(proba[k_sorted[0]])
    top2_label = classes[k_sorted[1]] if len(classes) > 1 else ""
    top2_conf = float(proba[k_sorted[1]]) if len(classes) > 1 else 0.0

    return top1_label, top1_conf, top2_label, top2_conf