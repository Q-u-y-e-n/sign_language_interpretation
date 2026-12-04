"""
Bộ xử lý Tiếng Việt & Chuyển đổi cú pháp VSL -> Tiếng Việt chuẩn
(Tích hợp bộ nhớ lịch sử phiên dịch + các quy tắc cú pháp VSL).
"""
import re

VOWELS_TABLE = {
    'A': ['A', 'Á', 'À', 'Ả', 'Ã', 'Ạ'],
    'Ă': ['Ă', 'Ắ', 'Ằ', 'Ẳ', 'Ẵ', 'Ặ'],
    'Â': ['Â', 'Ấ', 'Ầ', 'Ẩ', 'Ẫ', 'Ậ'],
    'E': ['E', 'É', 'È', 'Ẻ', 'Ẽ', 'Ẹ'],
    'Ê': ['Ê', 'Ế', 'Ề', 'Ể', 'Ễ', 'Ệ'],
    'I': ['I', 'Í', 'Ì', 'Ỉ', 'Ĩ', 'Ị'],
    'O': ['O', 'Ó', 'Ò', 'Ỏ', 'Õ', 'Ọ'],
    'Ô': ['Ô', 'Ố', 'Ồ', 'Ổ', 'Ỗ', 'Ộ'],
    'Ơ': ['Ơ', 'Ớ', 'Ờ', 'Ở', 'Ỡ', 'Ợ'],
    'U': ['U', 'Ú', 'Ù', 'Ủ', 'Ũ', 'Ụ'],
    'Ư': ['Ư', 'Ứ', 'Ừ', 'Ử', 'Ữ', 'Ự'],
    'Y': ['Y', 'Ý', 'Ỳ', 'Ỷ', 'Ỹ', 'Ỵ'],
}

TONE_INDEX = {
    'NGANG': 0,
    'SAC': 1,
    'HUYEN': 2,
    'HOI': 3,
    'NGA': 4,
    'NANG': 5,
}

HAT_MAP = {
    'DAU_MU': {'A': 'Â', 'E': 'Ê', 'O': 'Ô'},
    'DAU_TRANG': {'A': 'Ă'},
    'DAU_MOC': {'O': 'Ơ', 'U': 'Ư'},
}


def _decompose_char(ch):
    upper = ch.upper()
    is_lower = ch.islower()
    for base, forms in VOWELS_TABLE.items():
        if upper in forms:
            return base, forms.index(upper), is_lower
    return None, -1, is_lower


def _compose_char(base, tone_idx, is_lower):
    ch = VOWELS_TABLE[base][tone_idx]
    return ch.lower() if is_lower else ch


def apply_static_char(text, label, mode="ALPHA"):
    lbl = str(label).strip().upper()
    if lbl == "DD":
        lbl = "Đ"

    if mode == "NUM":
        return text + lbl

    if lbl in HAT_MAP:
        if not text:
            return text
        mapping = HAT_MAP[lbl]
        chars = list(text)
        for i in range(len(chars) - 1, -1, -1):
            if chars[i] == " ":
                break
            base, tone_idx, is_lower = _decompose_char(chars[i])
            if base in mapping:
                chars[i] = _compose_char(mapping[base], tone_idx, is_lower)
                return "".join(chars)
        return text

    return text + lbl


def apply_mark_to_text(text, mark_label):
    if not text:
        return text
    tone_idx = TONE_INDEX.get(str(mark_label).strip().upper(), 0)
    if tone_idx == 0:
        return text

    chars = list(text)
    end = len(chars) - 1
    while end >= 0 and chars[end] == " ":
        end -= 1
    if end < 0:
        return text

    start = end
    while start > 0 and chars[start - 1] != " ":
        start -= 1

    vowel_positions = []
    for i in range(start, end + 1):
        base, _, _ = _decompose_char(chars[i])
        if base is not None:
            vowel_positions.append((i, base))

    if not vowel_positions:
        return text

    target_idx = None
    for pos, base in vowel_positions:
        if base in ('Â', 'Ă', 'Ê', 'Ô', 'Ơ', 'Ư'):
            target_idx = pos
            break

    if target_idx is None:
        if len(vowel_positions) == 1:
            target_idx = vowel_positions[0][0]
        elif len(vowel_positions) >= 2:
            last_pos, last_base = vowel_positions[-1]
            if last_pos == end and last_base in ('I', 'Y', 'U', 'O'):
                target_idx = vowel_positions[-2][0]
            else:
                target_idx = last_pos

    base, _, is_lower = _decompose_char(chars[target_idx])
    chars[target_idx] = _compose_char(base, tone_idx, is_lower)
    return "".join(chars)


def apply_word(text, word):
    w = str(word).strip()
    if not w:
        return text
    if not text:
        return w
    if text.endswith(" "):
        return text + w
    return text + " " + w


def normalize_vsl_sentence(text, history_manager=None):
    raw = re.sub(r"\s+", " ", str(text)).strip()
    if not raw:
        return raw

    if history_manager is not None:
        cached = history_manager.lookup_phrase(raw)
        if cached:
            return cached

    s = raw

    # Quy tắc phủ định đặt cuối động từ -> đảo lại trước động từ
    s = re.sub(r"\b(ăn|đi|học|chơi|thích|biết|muốn|làm|ngủ|uống|vui|buồn)\s+(không|chưa)\b", r"\2 \1", s, flags=re.IGNORECASE)

    # Quy tắc danh từ + số đếm -> số đếm + danh từ
    s = re.sub(r"\b(tuổi)\s+(\d+)\b", r"\2 \1", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(quả táo|người|cái|quyển sách|con)\s+(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\b", r"\2 \1", s, flags=re.IGNORECASE)

    # Quy tắc S-O-V -> S-V-O
    s = re.sub(
        r"\b(tôi|mình|bạn|cô ấy|anh ấy)\s+(cơm|táo|nước|sách|bài)\s+(ăn|uống|đọc|học|viết)\b",
        r"\1 \3 \2",
        s,
        flags=re.IGNORECASE,
    )

    # Quy tắc từ nghi vấn ở cuối câu -> thêm dấu "?"
    if re.search(r"\b(gì|ai|mấy|bao nhiêu|ở đâu|khi nào|thế nào)\s*$", s, flags=re.IGNORECASE):
        if not s.endswith("?"):
            s += "?"

    s = s[0].upper() + s[1:] if len(s) > 1 else s.upper()
    return s