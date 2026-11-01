"""
Tách nét + trích đặc trưng cho KÝ HIỆU ĐỘNG (dấu thanh, dấu câu, từ ngữ).
"""
import numpy as np
from collections import deque

N_JOINTS = 21
FRAME_DIM = N_JOINTS * 2

# ---- Tham số tách nét (Đã tối ưu để bắt nhạy dấu nặng và nét vẽ nhanh) ----
START_THR = 0.045     # Hạ ngưỡng bắt đầu để bắt kịp nét vẽ nhẹ/ngắn
STOP_THR = 0.025      # Ngưỡng dừng nét
IDLE_FRAMES = 4       # Giảm số frame chờ dừng nét để chốt kết quả nhanh
PRE_ROLL = 4          # Lấy thêm frame trước khi tăng tốc
POST_ROLL = 3
MIN_SEG_FRAMES = 3    # Cho phép nét ngắn (rất quan trọng cho dấu nặng)
MAX_SEG_FRAMES = 90   # ~3 giây ở 30 FPS
MAX_MISSING = 5       # Mất tay quá số frame này thì kết thúc nét
EMA = 0.55
MIN_HAND_SCALE = 0.03

# ---- Tham số đặc trưng ----
K_TRAJ = 16           # Số mốc lấy mẫu quỹ đạo
S_SHAPE = 6           # Số mốc thời gian lấy hình dạng bàn tay


# --------------------------------------------------------------------------
# Xử lý Frame
# --------------------------------------------------------------------------
def landmarks_to_frame(hand_landmarks, aspect):
    """Chuyển 1 bàn tay thành vector 42 số [x0, y0, x1, y1, ...]; aspect = width/height."""
    out = np.empty(FRAME_DIM, dtype=np.float32)
    for i, p in enumerate(hand_landmarks.landmark):
        out[2 * i] = p.x * aspect
        out[2 * i + 1] = p.y
    return out


def frames_to_array(frames):
    """Chuyển list[frame | None] thành ndarray (T, 42), frame mất tay gán NaN."""
    return np.array(
        [np.full(FRAME_DIM, np.nan, dtype=np.float32) if f is None else f for f in frames],
        dtype=np.float32,
    )


def hand_scale(frame):
    p = frame.reshape(N_JOINTS, 2)
    return max(float(np.linalg.norm(p[0] - p[9])), MIN_HAND_SCALE)


def motion_between(prev, cur):
    """Tính vận tốc chuẩn hóa theo kích thước bàn tay."""
    a = prev.reshape(N_JOINTS, 2)
    b = cur.reshape(N_JOINTS, 2)
    d = np.linalg.norm(b - a, axis=1)
    return float(max(d[8], d.mean()) / hand_scale(cur))


def fill_missing(frames):
    """Nội suy các frame bị mất dấu bàn tay."""
    if isinstance(frames, np.ndarray):
        arr = frames.astype(np.float64).copy()
    else:
        arr = np.array(
            [np.full(FRAME_DIM, np.nan) if f is None else np.asarray(f, dtype=np.float64) for f in frames]
        )
    if arr.ndim != 2 or len(arr) == 0:
        return None
    ok = ~np.isnan(arr).any(axis=1)
    if ok.sum() < 2 or ok.sum() < 0.5 * len(arr):
        return None
    idx = np.arange(len(arr))
    for c in range(arr.shape[1]):
        arr[:, c] = np.interp(idx, idx[ok], arr[ok, c])
    return arr


# --------------------------------------------------------------------------
# Tách nét động
# --------------------------------------------------------------------------
def smoothed_speeds(seq):
    sp = np.zeros(len(seq))
    s = 0.0
    for i in range(1, len(seq)):
        s = EMA * s + (1 - EMA) * motion_between(seq[i - 1], seq[i])
        sp[i] = s
    return sp


def trim_segment(seq):
    """Cắt bỏ đoạn bất động ở đầu/cuối chuỗi."""
    sp = smoothed_speeds(seq)
    first = np.where(sp > START_THR)[0]
    if len(first) == 0:
        return seq
    last = np.where(sp > STOP_THR)[0][-1]
    return seq[max(first[0] - PRE_ROLL, 0): min(last + POST_ROLL + 1, len(seq))]


def finalize_segment(frames):
    """Chuẩn hóa list frame thô thành ndarray (T, 42) đã nội suy."""
    arr = fill_missing(frames)
    if arr is None:
        return None
    seq = trim_segment(arr)
    return seq if len(seq) >= MIN_SEG_FRAMES else None


class MotionSegmenter:
    """
    Máy trạng thái tự động phân đoạn nét vẽ: CHỜ -> GHI -> KẾT THÚC.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.speed = 0.0
        self.recording = False
        self.seg = []
        self.idle = 0
        self.missing = 0
        self.pre = deque(maxlen=PRE_ROLL)

    def _finish(self):
        seg = self.seg
        self.recording = False
        self.seg = []
        self.idle = 0
        self.missing = 0
        self.pre.clear()
        return seg

    def update(self, frame, allow_start=True):
        if frame is None:
            self.prev = None
            self.speed *= 0.5
            if self.recording:
                self.seg.append(None)
                self.missing += 1
                if self.missing >= MAX_MISSING:
                    return self._finish()
            else:
                self.pre.clear()
            return None

        self.missing = 0
        spd = 0.0 if self.prev is None else motion_between(self.prev, frame)
        self.prev = frame
        self.speed = EMA * self.speed + (1 - EMA) * spd

        if not self.recording:
            self.pre.append(frame)
            if allow_start and self.speed > START_THR:
                self.recording = True
                self.seg = list(self.pre)
                self.idle = 0
            return None

        self.seg.append(frame)
        self.idle = self.idle + 1 if self.speed < STOP_THR else 0
        if self.idle >= IDLE_FRAMES or len(self.seg) >= MAX_SEG_FRAMES:
            return self._finish()
        return None


# --------------------------------------------------------------------------
# Trích xuất đặc trưng vector cố định
# --------------------------------------------------------------------------
def _resample(arr, n):
    t = len(arr)
    if t == 1:
        return np.repeat(arr, n, axis=0)
    old = np.linspace(0, 1, t)
    new = np.linspace(0, 1, n)
    return np.stack([np.interp(new, old, arr[:, c]) for c in range(arr.shape[1])], axis=1)


def _path_len(x):
    return float(np.sum(np.linalg.norm(np.diff(x, axis=0), axis=1))) if len(x) > 1 else 0.0


def sequence_features(seq):
    """Biến đổi chuỗi (T, 42) thành vector cố định 327 chiều."""
    seq = np.asarray(seq, dtype=np.float64)
    t = len(seq)
    pts = seq.reshape(t, N_JOINTS, 2)
    scale = max(float(np.median(np.linalg.norm(pts[:, 0] - pts[:, 9], axis=1))), MIN_HAND_SCALE)

    wrist, tip = pts[:, 0], pts[:, 8]
    w_traj = (wrist - wrist[0]) / scale
    t_traj = (tip - tip[0]) / scale
    shape = ((pts - wrist[:, None, :]) / scale).reshape(t, -1)

    extra = [
        _path_len(w_traj), _path_len(t_traj),
        np.ptp(w_traj[:, 0]), np.ptp(w_traj[:, 1]),
        np.ptp(t_traj[:, 0]), np.ptp(t_traj[:, 1]),
        w_traj[-1, 0], w_traj[-1, 1], t_traj[-1, 0], t_traj[-1, 1],
        t / 30.0,
    ]
    return np.concatenate([
        _resample(w_traj, K_TRAJ).ravel(),
        _resample(t_traj, K_TRAJ).ravel(),
        _resample(shape, S_SHAPE).ravel(),
        np.array(extra),
    ]).astype(np.float32)


def classify_segment(model, scaler, seq):
    """Phân loại chuỗi nét vẽ, trả về 2 nhãn có xác suất cao nhất."""
    feat = sequence_features(seq).reshape(1, -1)
    proba = model.predict_proba(scaler.transform(feat))[0]
    order = np.argsort(proba)[::-1]
    b = order[0]
    s = order[1] if len(order) > 1 else order[0]
    return str(model.classes_[b]), float(proba[b]), str(model.classes_[s]), float(proba[s])


def augment_sequence(seq, rng):
    """Data augmentation cho chuỗi động."""
    t = len(seq)
    pts = np.asarray(seq, dtype=np.float64).reshape(t, N_JOINTS, 2).copy()
    c = pts[0, 0]
    a = np.deg2rad(rng.uniform(-10, 10))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = ((pts - c) @ rot.T) * rng.uniform(0.9, 1.1) + c
    pts += rng.normal(0, 0.0015, pts.shape)
    out = pts.reshape(t, -1)

    new_t = max(int(round(t * rng.uniform(0.8, 1.25))), 4)
    old, new = np.linspace(0, 1, t), np.linspace(0, 1, new_t)
    return np.stack([np.interp(new, old, out[:, k]) for k in range(out.shape[1])], axis=1)



def landmarks_to_frame_2hands(results, aspect_ratio):
    """
    Trích xuất vector 84 chiều cho mỗi frame:
    - 42 chiều tay Trái (21 landmarks x [x * aspect, y])
    - 42 chiều tay Phải (21 landmarks x [x * aspect, y])
    Nếu thiếu tay nào thì bù 42 số 0.0 cho tay đó.
    """
    left_vec = [0.0] * 42
    right_vec = [0.0] * 42

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label  # 'Left' hoặc 'Right'
            vec = []
            for lm in hand_lms.landmark:
                vec.extend([lm.x * aspect_ratio, lm.y])

            # Chú ý: MediaPipe khi soi gương (flip frame) nhãn Left/Right có thể tương ứng tay thực tế
            if label == "Left":
                left_vec = vec
            else:
                right_vec = vec

    return left_vec + right_vec  # Vector đúng 84 chiều