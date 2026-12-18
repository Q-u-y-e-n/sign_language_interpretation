import math
import numpy as np
import cv2
import src.preprocessing.dynamic_features as _df

from src.preprocessing.dynamic_features import (
    fill_missing,
    trim_segment,
    _finger_curls_from_frame,
    _count_flips,
)

# Tự động dùng từ dynamic_features.py nếu có, nếu không thì dùng bản định nghĩa sẵn tại đây
TONE_LABELS = getattr(_df, "TONE_LABELS", ("SAC", "HUYEN", "HOI", "NGA", "NANG"))


def _resample_2d(pts, n_steps):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) == 1:
        return np.repeat(pts, n_steps, axis=0)
    old_t = np.linspace(0.0, 1.0, len(pts))
    new_t = np.linspace(0.0, 1.0, n_steps)
    out = np.empty((n_steps, pts.shape[1]), dtype=np.float32)
    for c in range(pts.shape[1]):
        out[:, c] = np.interp(new_t, old_t, pts[:, c])
    return out


def _default_prepare_tone_segment(seq):
    if seq is None:
        return None
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 42 or len(arr) < 3:
        return None
    arr = arr[:, :42]
    filled = fill_missing(arr)
    if filled is None or len(filled) < 3:
        return None
    trimmed = trim_segment(filled, speed_thr=0.008)
    return (trimmed if len(trimmed) >= 3 else filled).astype(np.float32)


def _tip_kinematics(pts, scale, min_amp_norm=0.04):
    rel = (pts - pts[0]) / scale
    dx, dy = float(rel[-1, 0]), float(rel[-1, 1])
    disp = float(math.hypot(dx, dy))
    diffs = np.diff(rel, axis=0)
    dist = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) + 1e-6
    straight = disp / dist
    span_x = float(np.max(rel[:, 0]) - np.min(rel[:, 0]))
    span_y = float(np.max(rel[:, 1]) - np.min(rel[:, 1]))
    lowest_y = float(np.max(rel[:, 1]))
    hook_up = lowest_y - float(rel[-1, 1])
    drop_down = lowest_y - float(rel[0, 1])
    flips_x = float(_count_flips(rel[:, 0], min_amp=min_amp_norm))
    flips_y = float(_count_flips(rel[:, 1], min_amp=min_amp_norm))
    return [dx, dy, disp, dist, straight, span_x, span_y, hook_up, drop_down, flips_x, flips_y]


def _default_tone_sequence_features(seq):
    arr = np.asarray(seq, dtype=np.float32)[:, :42]
    n_frames = len(arr)
    wrist, mid_mcp = arr[:, :2], arr[:, 18:20]
    scale = max(float(np.median(np.hypot(mid_mcp[:, 0] - wrist[:, 0], mid_mcp[:, 1] - wrist[:, 1]))), 0.03)
    pinky, idx_tip = arr[:, 40:42], arr[:, 16:18]
    w_rel, p_rel, i_rel = (wrist - wrist[0]) / scale, (pinky - pinky[0]) / scale, (idx_tip - idx_tip[0]) / scale

    feats = []
    feats.extend(_resample_2d(w_rel, 12).ravel())
    feats.extend(_resample_2d(p_rel, 12).ravel())
    feats.extend(_resample_2d(i_rel, 12).ravel())
    feats.extend(np.diff(_resample_2d(p_rel, 9), axis=0).ravel())
    feats.extend(np.diff(_resample_2d(i_rel, 9), axis=0).ravel())

    w_dx, w_dy = float(w_rel[-1, 0]), float(w_rel[-1, 1])
    w_disp = float(math.hypot(w_dx, w_dy))
    w_diffs = np.diff(w_rel, axis=0)
    w_dist = float(np.sum(np.hypot(w_diffs[:, 0], w_diffs[:, 1]))) + 1e-6
    feats.extend([w_dx, w_dy, w_disp, w_dist, w_disp / w_dist])

    p_stats, i_stats = _tip_kinematics(pinky, scale), _tip_kinematics(idx_tip, scale)
    feats.extend(p_stats)
    feats.extend(i_stats)

    p_rel_w, i_rel_w = p_rel - w_rel, i_rel - w_rel
    feats.extend([
        float(p_rel_w[-1, 0]), float(p_rel_w[-1, 1]),
        float(i_rel_w[-1, 0]), float(i_rel_w[-1, 1]),
        p_stats[2] / (w_disp + 0.05), i_stats[2] / (w_disp + 0.05),
    ])

    c_start = np.array(_finger_curls_from_frame(arr[0]), dtype=np.float32)
    c_mid = np.array(_finger_curls_from_frame(arr[n_frames // 2]), dtype=np.float32)
    c_end = np.array(_finger_curls_from_frame(arr[-1]), dtype=np.float32)
    feats.extend(c_start)
    feats.extend(c_mid)
    feats.extend(c_end)
    feats.extend(c_end - c_start)
    feats.append(float(n_frames) / 30.0)
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


prepare_tone_segment = getattr(_df, "prepare_tone_segment", _default_prepare_tone_segment)
tone_sequence_features = getattr(_df, "tone_sequence_features", _default_tone_sequence_features)


def _palm_scale(frame_42):
    """Tính kích thước lòng bàn tay (khoảng cách cổ tay 0 -> khớp gốc ngón giữa 9)."""
    wx, wy = float(frame_42[0]), float(frame_42[1])
    mx, my = float(frame_42[18]), float(frame_42[19])
    return max(math.hypot(mx - wx, my - wy), 0.03)


def is_tone_pose(frame_42):
    """
    Kiểm tra bàn tay có đang ở đúng tư thế vẽ dấu thanh hay không:
    - Ngón út (mốc 20) duỗi thẳng rõ rệt so với cổ tay (mốc 0).
    - 3 ngón trỏ (8), giữa (12), áp út (16) gập gọn vào lòng bàn tay.
    """
    if frame_42 is None or len(frame_42) < 42 or np.isnan(frame_42[:42]).any():
        return False

    scale = _palm_scale(frame_42)
    wx, wy = float(frame_42[0]), float(frame_42[1])

    def dist_norm(lm_idx):
        x, y = float(frame_42[lm_idx * 2]), float(frame_42[lm_idx * 2 + 1])
        return math.hypot(x - wx, y - wy) / scale

    pinky_tip, pinky_pip = dist_norm(20), dist_norm(18)
    idx_tip, idx_pip = dist_norm(8), dist_norm(6)
    mid_tip, mid_pip = dist_norm(12), dist_norm(10)
    ring_tip, ring_pip = dist_norm(16), dist_norm(14)

    pinky_extended = (pinky_tip > 1.25) and (pinky_tip > pinky_pip + 0.18)
    others_curled = (
        (idx_tip < idx_pip + 0.12)
        and (mid_tip < mid_pip + 0.12)
        and (ring_tip < ring_pip + 0.12)
    )
    return bool(pinky_extended and others_curled)


class ToneStrokeRecorder:
    """
    Bộ ghi quỹ đạo dấu thanh chuyên biệt:
    - Chặn hoàn toàn việc nhận nhầm khi đổi chữ cái tĩnh.
    - Ghi trọn vẹn nét vẽ dài (tối đa 75 frame ~ 2.5s), không ngắt giữa chừng ở điểm uốn.
    """

    def __init__(
        self,
        start_speed=0.014,
        stop_speed=0.009,
        min_frames=10,
        max_frames=75,
        end_still_frames=10,
        pose_exit_frames=5,
        min_path_norm=0.32,
        conf_threshold=0.62,
        cooldown_frames=12,
    ):
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.end_still_frames = end_still_frames
        self.pose_exit_frames = pose_exit_frames
        self.min_path_norm = min_path_norm
        self.conf_threshold = conf_threshold
        self.cooldown_frames = cooldown_frames

        self.reset()
        self.cooldown = 0

    def reset(self):
        self.recording = False
        self.frames = []
        self.trail_px = []
        self.prev_pinky = None
        self.still_count = 0
        self.non_pose_count = 0
        self.pose_ok_count = 0

    @property
    def is_active(self):
        return self.recording

    def update(self, frame_42, img_w, img_h, aspect_ratio=1.0, can_accept_tone=True):
        if self.cooldown > 0:
            self.cooldown -= 1

        if frame_42 is None or np.isnan(frame_42[:42]).any():
            if self.recording:
                return self._finalize_if_valid()
            self.prev_pinky = None
            return None

        if not can_accept_tone:
            self.reset()
            return None

        arr = np.asarray(frame_42[:42], dtype=np.float32)
        pose_ok = is_tone_pose(arr)
        pinky = arr[40:42].copy()

        scale = _palm_scale(arr)
        speed = 0.0
        if self.prev_pinky is not None:
            speed = float(np.linalg.norm(pinky - self.prev_pinky)) / scale
        self.prev_pinky = pinky

        if not self.recording:
            if self.cooldown == 0 and pose_ok and speed >= self.start_speed:
                self.recording = True
                self.frames = [arr]
                self.pose_ok_count = 1
                self.still_count = 0
                self.non_pose_count = 0
                px = int((pinky[0] / aspect_ratio) * img_w)
                py = int(pinky[1] * img_h)
                self.trail_px = [(px, py)]
            return None

        self.frames.append(arr)
        px = int((pinky[0] / aspect_ratio) * img_w)
        py = int(pinky[1] * img_h)
        self.trail_px.append((px, py))

        if pose_ok:
            self.pose_ok_count += 1
            self.non_pose_count = 0
        else:
            self.non_pose_count += 1

        if speed < self.stop_speed:
            self.still_count += 1
        else:
            self.still_count = 0

        should_stop = (
            (self.still_count >= self.end_still_frames)
            or (self.non_pose_count >= self.pose_exit_frames)
            or (len(self.frames) >= self.max_frames)
        )
        if should_stop:
            return self._finalize_if_valid()

        return None

    def _finalize_if_valid(self):
        seq = np.array(self.frames, dtype=np.float32)
        total = len(seq)
        pose_ratio = self.pose_ok_count / max(total, 1)
        self.reset()

        if total < self.min_frames or pose_ratio < 0.65:
            return None

        scale = _palm_scale(seq[0])
        pinky_pts = seq[:, 40:42]
        path_len = float(np.sum(np.linalg.norm(np.diff(pinky_pts, axis=0), axis=1))) / scale
        if path_len < self.min_path_norm:
            return None

        self.cooldown = self.cooldown_frames
        return seq

    def predict(self, seq, tone_model, tone_scaler):
        if seq is None or tone_model is None or tone_scaler is None:
            return None, 0.0

        prep = prepare_tone_segment(seq)
        if prep is None:
            return None, 0.0

        feat = tone_sequence_features(prep).reshape(1, -1)
        feat_sc = tone_scaler.transform(feat)
        probs = tone_model.predict_proba(feat_sc)[0]
        best_idx = int(np.argmax(probs))
        best_lbl = str(tone_model.classes_[best_idx]).upper()
        best_conf = float(probs[best_idx])

        if best_lbl in TONE_LABELS and best_conf >= self.conf_threshold:
            return best_lbl, best_conf
        return None, best_conf

    def draw_trail(self, bgr_img):
        if not self.recording or len(self.trail_px) < 2:
            return bgr_img
        for i in range(1, len(self.trail_px)):
            cv2.line(bgr_img, self.trail_px[i - 1], self.trail_px[i], (255, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(bgr_img, self.trail_px[-1], 6, (0, 255, 255), -1)
        return bgr_img