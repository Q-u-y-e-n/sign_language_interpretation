"""
Bộ máy ghép chữ tiếng Việt từ ký hiệu.

  apply_static_char : thêm chữ cái / dấu cách / dấu mũ-móc-trăng (ký hiệu tĩnh)
  apply_mark_to_text: thêm dấu thanh (sắc huyền hỏi ngã nặng) hoặc dấu câu (ký hiệu động)
  apply_word        : thêm nguyên một từ (ký hiệu động dạng từ ngữ)

Dấu thanh được đặt đúng quy tắc chính tả: ưu tiên nguyên âm có mũ/móc/trăng
(TIÊNG + sắc -> TIẾNG), "qu"/"gi" không tính là nguyên âm, cụm oa/oe/uy mở
đặt ở nguyên âm thứ hai (HOÀ, THUỲ), còn lại theo luật nguyên âm đôi/ba.
"""
import unicodedata

TONE_MARKS = {
    'SAC': '\u0301',
    'HUYEN': '\u0300',
    'HOI': '\u0309',
    'NGA': '\u0303',
    'NANG': '\u0323',
}
_MARK_TO_TONE = {v: k for k, v in TONE_MARKS.items()}

VOWELS = set("AEIOUYĂÂÊÔƠƯ")
MODIFIED = set("ĂÂÊÔƠƯ")

STATIC_MODIFIERS = {
    'DAU_MU':    {'A': 'Â', 'E': 'Ê', 'O': 'Ô'},
    'DAU_MOC':   {'O': 'Ơ', 'U': 'Ư'},
    'DAU_TRANG': {'A': 'Ă'},
}


# --------------------------------------------------------------------------
# Tiện ích Unicode
# --------------------------------------------------------------------------
def _nfc(s):
    return unicodedata.normalize('NFC', s)


def _split_tone(ch):
    """'Ấ' -> ('Â', 'SAC'); 'A' -> ('A', None)."""
    tone, rest = None, []
    for c in unicodedata.normalize('NFD', ch):
        if c in _MARK_TO_TONE:
            tone = _MARK_TO_TONE[c]
        else:
            rest.append(c)
    return _nfc(''.join(rest)), tone


def _add_tone(ch, tone):
    base, _ = _split_tone(ch)
    if tone is None:
        return base
    return _nfc(unicodedata.normalize('NFD', base) + TONE_MARKS[tone])


def _base_upper(ch):
    return _split_tone(ch)[0].upper()


# --------------------------------------------------------------------------
# Âm tiết cuối + vị trí đặt dấu
# --------------------------------------------------------------------------
def _last_syllable_span(text):
    end = len(text)
    while end > 0 and text[end - 1].isspace():
        end -= 1
    start = end
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    return (start, end) if start < end else None


def _find_cluster(syl):
    """Cụm nguyên âm cuối của âm tiết -> (chỉ số đầu, chỉ số cuối) hoặc None."""
    base = [_base_upper(c) for c in syl]
    isv = [b in VOWELS for b in base]
    if len(base) >= 2 and base[0] == 'Q' and base[1] == 'U':
        isv[1] = False                                   # qu-: U là phụ âm
    elif len(base) >= 3 and base[0] == 'G' and base[1] == 'I' and isv[2]:
        isv[1] = False                                   # gi + nguyên âm: I là phụ âm
    i = len(syl) - 1
    while i >= 0 and not isv[i]:
        i -= 1
    if i < 0:
        return None
    j = i
    while j > 0 and isv[j - 1]:
        j -= 1
    return j, i


def _tone_position(chars, i0, i1):
    idxs = list(range(i0, i1 + 1))
    modified = [i for i in idxs if _base_upper(chars[i]) in MODIFIED]
    if modified:
        return modified[-1]                              # ưu tiên Â Ê Ô Ơ Ư Ă (ươ -> ơ)
    if len(idxs) == 1:
        return idxs[0]
    closed = i1 < len(chars) - 1                         # có phụ âm cuối
    if len(idxs) == 2:
        pair = ''.join(_base_upper(chars[i]) for i in idxs)
        if closed or pair in ('OA', 'OE', 'UY'):
            return idxs[1]
        return idxs[0]
    return idxs[1]                                       # nguyên âm ba: đặt ở giữa


def _apply_tone(syl, tone):
    chars = [_split_tone(c)[0] for c in syl]             # bỏ dấu thanh cũ
    cl = _find_cluster(chars)
    if cl is None:
        return syl
    pos = _tone_position(chars, *cl)
    chars[pos] = _add_tone(chars[pos], tone)
    return ''.join(chars)


def _current_tone(syl):
    for c in syl:
        t = _split_tone(c)[1]
        if t:
            return t
    return None


def _retone(syl):
    """Đặt lại dấu thanh đúng vị trí (sau khi thêm mũ/móc/trăng)."""
    t = _current_tone(syl)
    return _apply_tone(syl, t) if t else syl


# --------------------------------------------------------------------------
# API chính
# --------------------------------------------------------------------------
def apply_static_char(current_text, char_label):
    if not char_label:
        return current_text
    text = _nfc(current_text)

    if char_label == 'SPACE':
        return text + " " if text and not text.endswith(" ") else text

    if char_label in ('DD', 'Đ'):
        return text + 'Đ'

    if char_label in STATIC_MODIFIERS:
        span = _last_syllable_span(text)
        if span is None:
            return text
        s, e = span
        syl = list(text[s:e])
        table = STATIC_MODIFIERS[char_label]
        for i in range(len(syl) - 1, -1, -1):
            base, tone = _split_tone(syl[i])
            key = base.upper()
            if key in table:
                new = table[key]
                if base.islower():
                    new = new.lower()
                syl[i] = _add_tone(new, tone)
                return text[:s] + _retone(''.join(syl)) + text[e:]
        return text

    return text + char_label


def apply_mark_to_text(current_text, mark_label):
    """Dấu câu và 5 dấu thanh (ký hiệu động)."""
    if not current_text:
        return current_text
    text = _nfc(current_text)

    if mark_label == 'CHAM':
        return text.rstrip().rstrip('.,') + ". "
    if mark_label == 'PHAY':
        return text.rstrip().rstrip('.,') + ", "

    if mark_label in TONE_MARKS:
        span = _last_syllable_span(text)
        if span is None:
            return text
        s, e = span
        return text[:s] + _apply_tone(text[s:e], mark_label) + text[e:]

    return text


def apply_word(current_text, word_text):
    """Thêm nguyên một từ/cụm từ (ký hiệu động dạng từ ngữ), tự thêm dấu cách."""
    word_text = (word_text or "").strip()
    if not word_text:
        return current_text
    text = _nfc(current_text)
    if text and not text.endswith(" "):
        text += " "
    return text + word_text + " "


# --------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        (apply_mark_to_text("TIÊNG", "SAC"), "TIẾNG"),
        (apply_mark_to_text("TOAN", "SAC"), "TOÁN"),
        (apply_mark_to_text("HOA", "HUYEN"), "HOÀ"),
        (apply_mark_to_text("QUA", "SAC"), "QUÁ"),
        (apply_mark_to_text("GIA", "HUYEN"), "GIÀ"),
        (apply_mark_to_text("GI", "HUYEN"), "GÌ"),
        (apply_mark_to_text("THUY", "HUYEN"), "THUỲ"),
        (apply_mark_to_text("NGOAI", "HUYEN"), "NGOÀI"),
        (apply_mark_to_text("MAI", "HUYEN"), "MÀI"),
        (apply_mark_to_text("TIẾNG", "HUYEN"), "TIỀNG"),
        (apply_mark_to_text("XIN CHAO ", "HUYEN"), "XIN CHÀO "),
        (apply_mark_to_text("CHAO", "NANG"), "CHẠO"),
        (apply_mark_to_text("A", "CHAM"), "A. "),
        (apply_mark_to_text("A, ", "CHAM"), "A. "),
    ]
    t = "DUOC"
    t = apply_static_char(t, "DAU_MOC")
    t = apply_static_char(t, "DAU_MOC")
    tests.append((t, "DƯƠC"))
    tests.append((apply_mark_to_text(t, "NANG"), "DƯỢC"))
    tests.append((apply_static_char("TIENG", "DAU_MU"), "TIÊNG"))
    tests.append((apply_static_char("TOAN", "SPACE"), "TOAN "))
    tests.append((apply_static_char("D", "DD"), "DĐ"))
    tests.append((apply_word("XIN ", "CẢM ƠN"), "XIN CẢM ƠN "))
    tests.append((apply_word("", "TÔI"), "TÔI "))

    bad = [(got, want) for got, want in tests if got != want]
    for got, want in bad:
        print(f"SAI: nhận {got!r}, mong đợi {want!r}")
    print("Tất cả test đạt." if not bad else f"{len(bad)} test lỗi.")