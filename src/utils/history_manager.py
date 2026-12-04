"""
Quản lý Lịch sử Phiên dịch & Tự học thích nghi (Adaptive Prior + Online Prototypes).
- Lưu lịch sử các phiên dịch vào data/history/translation_history.json.
- Ghi nhớ ánh xạ câu VSL -> Tiếng Việt chuẩn đã xác nhận (tăng tốc và độ chính xác dịch câu).
- Tính trọng số tiên nghiệm (Unigram / Bigram) để phân giải nhanh các ký hiệu dễ nhầm.
- Lưu trữ vector đặc trưng 357 chiều độ tin cậy cao của người dùng vào saved_models/user_adaptive_prototypes.npz.
"""
import os
import json
import time
import math
import numpy as np

HISTORY_DIR = os.path.join("data", "history")
HISTORY_FILE = os.path.join(HISTORY_DIR, "translation_history.json")
ADAPTIVE_PROTO_FILE = os.path.join("saved_models", "user_adaptive_prototypes.npz")
MAX_VECTORS_PER_LABEL = 15


class HistoryManager:
    def __init__(self):
        os.makedirs(HISTORY_DIR, exist_ok=True)
        os.makedirs("saved_models", exist_ok=True)
        self.data = {
            "records": [],
            "token_counts": {},
            "bigram_counts": {},
            "phrase_map": {},
        }
        self.adaptive_vectors = {}
        self._load_history()
        self._load_adaptive_vectors()

    def _load_history(self):
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.data["records"] = loaded.get("records", [])
                    self.data["token_counts"] = loaded.get("token_counts", {})
                    self.data["bigram_counts"] = loaded.get("bigram_counts", {})
                    self.data["phrase_map"] = loaded.get("phrase_map", {})
            except Exception as e:
                print(f"[Cảnh báo History] Không đọc được file lịch sử: {e}")

    def _save_history(self):
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Cảnh báo History] Không lưu được file lịch sử: {e}")

    def _load_adaptive_vectors(self):
        if os.path.exists(ADAPTIVE_PROTO_FILE):
            try:
                with np.load(ADAPTIVE_PROTO_FILE, allow_pickle=False) as zf:
                    for key in zf.files:
                        mat = zf[key]
                        if mat.ndim == 2 and len(mat) > 0:
                            self.adaptive_vectors[key] = [row.astype(np.float32) for row in mat]
            except Exception as e:
                print(f"[Cảnh báo AdaptiveProto] Không nạp được vector thích nghi: {e}")

    def _save_adaptive_vectors(self):
        if not self.adaptive_vectors:
            return
        try:
            arrays = {
                lbl: np.vstack(vecs).astype(np.float32)
                for lbl, vecs in self.adaptive_vectors.items()
                if len(vecs) > 0
            }
            np.savez_compressed(ADAPTIVE_PROTO_FILE, **arrays)
        except Exception as e:
            print(f"[Cảnh báo AdaptiveProto] Không lưu được vector thích nghi: {e}")

    def add_online_sample(self, label, scaled_feat_vec):
        lbl = str(label).strip().upper()
        if not lbl or lbl == "REST" or scaled_feat_vec is None:
            return
        vec = np.asarray(scaled_feat_vec, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return
        unit_vec = (vec / norm).astype(np.float32)

        bucket = self.adaptive_vectors.setdefault(lbl, [])
        if bucket:
            sims = np.vstack(bucket) @ unit_vec
            if float(np.max(sims)) > 0.985:
                return
        bucket.append(unit_vec)
        if len(bucket) > MAX_VECTORS_PER_LABEL:
            bucket.pop(0)
        self._save_adaptive_vectors()

    def get_adaptive_prototypes(self):
        out = {}
        for lbl, vecs in self.adaptive_vectors.items():
            if not vecs:
                continue
            mat = np.vstack(vecs).astype(np.float32)
            centroid = np.mean(mat, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-6:
                centroid = centroid / c_norm
            out[lbl] = {
                "samples": mat,
                "centroid": centroid.astype(np.float32),
                "count": len(vecs),
            }
        return out

    def get_prior_weights(self, prev_label=None):
        weights = {}
        token_counts = self.data.get("token_counts", {})
        total_tokens = sum(token_counts.values())
        if total_tokens > 0:
            for lbl, cnt in token_counts.items():
                freq = cnt / total_tokens
                weights[lbl] = 1.0 + min(0.10, math.sqrt(freq) * 0.25)

        if prev_label:
            prev_key = str(prev_label).strip().upper()
            next_map = self.data.get("bigram_counts", {}).get(prev_key, {})
            total_next = sum(next_map.values())
            if total_next > 0:
                for nxt, cnt in next_map.items():
                    trans_prob = cnt / total_next
                    base_w = weights.get(nxt, 1.0)
                    weights[nxt] = min(1.22, base_w + trans_prob * 0.14)

        return weights

    def lookup_phrase(self, raw_vsl_text):
        key = " ".join(str(raw_vsl_text).strip().upper().split())
        if not key:
            return None
        return self.data.get("phrase_map", {}).get(key)

    def record_translation(self, raw_vsl, normalized_vi, token_sequence=None, pending_vectors=None):
        raw_clean = " ".join(str(raw_vsl).strip().split())
        vi_clean = " ".join(str(normalized_vi).strip().split())
        if not vi_clean:
            return

        if raw_clean:
            phrase_key = raw_clean.upper()
            self.data["phrase_map"][phrase_key] = vi_clean

        tokens = [str(t).strip().upper() for t in (token_sequence or []) if str(t).strip()]
        if tokens:
            tc = self.data["token_counts"]
            bc = self.data["bigram_counts"]
            for i, tok in enumerate(tokens):
                tc[tok] = tc.get(tok, 0) + 1
                if i > 0:
                    prev_tok = tokens[i - 1]
                    bc.setdefault(prev_tok, {})
                    bc[prev_tok][tok] = bc[prev_tok].get(tok, 0) + 1

        if pending_vectors:
            for lbl, vec in pending_vectors:
                self.add_online_sample(lbl, vec)

        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "raw_vsl": raw_clean,
            "normalized_vi": vi_clean,
            "tokens": tokens,
        }
        if not self.data["records"] or self.data["records"][-1].get("normalized_vi") != vi_clean:
            self.data["records"].append(record)
            if len(self.data["records"]) > 300:
                self.data["records"] = self.data["records"][-300:]

        self._save_history()

    def get_recent_records(self, limit=25):
        return list(reversed(self.data.get("records", [])[-limit:]))