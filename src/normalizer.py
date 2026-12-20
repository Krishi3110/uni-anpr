import re

# Indian registration formats:
#   standard: SS DD [L{0,3}] NNNN   e.g. MH12AB1234, DL8CAF5030, KA011234
#   Bharat (BH) series: YY BH NNNN L{1,2}   e.g. 22BH1234AA
STANDARD_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
BH_RE = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")

STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH", "JK",
    "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK",
    "TG", "TN", "TR", "TS", "UK", "UP", "WB",
}

# Characters OCR commonly confuses, by what the position must be.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1", "Z": "2", "S": "5",
            "B": "8", "G": "6", "T": "7", "A": "4"}
TO_LETTER = {"0": ["O", "D", "Q"], "1": ["I", "L"], "2": ["Z"], "4": ["A"], "5": ["S"], "6": ["G"],
             "7": ["T"], "8": ["B"]}


def _digits(s):
    out = [TO_DIGIT.get(c, c) for c in s]
    return "".join(out) if all(c.isdigit() for c in out) else None


def _letters(s):
    out = []
    for c in s:
        if c.isalpha():
            out.append(c)
        elif c in TO_LETTER:
            out.append(TO_LETTER[c][0])
        else:
            return None
    return "".join(out)


def _state(s):
    """Map the first two characters to a real state code, trying every confusion candidate."""
    opts = [[c] if c.isalpha() else TO_LETTER.get(c, []) for c in s]
    for a in opts[0]:
        for b in opts[1]:
            if a + b in STATE_CODES:
                return a + b
    return None


class TextNormalizer:
    def normalize(self, text):
        """Uppercase, strip non-alphanumerics, then repair common OCR confusions by plate position."""
        text = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
        if self.is_valid(text) and (BH_RE.match(text) or text[:2] in STATE_CODES):
            return text
        fixed = self._repair_bh(text) or self._repair_standard(text)
        return fixed or text

    @staticmethod
    def is_valid(text):
        return bool(STANDARD_RE.match(text) or BH_RE.match(text))

    def _repair_bh(self, t):
        if len(t) not in (9, 10) or t[2:4] not in ("BH", "8H", "BN"):
            return None
        yy, num, tail = _digits(t[:2]), _digits(t[4:8]), _letters(t[8:])
        cand = f"{yy}BH{num}{tail}" if yy and num and tail else None
        return cand if cand and BH_RE.match(cand) else None

    def _repair_standard(self, t):
        if not 6 <= len(t) <= 10:
            return None
        state, number = _state(t[:2]), _digits(t[-4:])
        if not state or not number:
            return None
        middle = t[2:-4]
        best = None
        for k in (2, 1):  # district is 1-2 digits, the rest is the 0-3 letter series
            if k > len(middle):
                continue
            district, series = _digits(middle[:k]), _letters(middle[k:])
            if district is None or series is None or len(series) > 3:
                continue
            changes = sum(a != b for a, b in zip(middle, district + series))
            if best is None or changes < best[0]:
                best = (changes, f"{state}{district}{series}{number}")
        return best[1] if best and STANDARD_RE.match(best[1]) else None

    def calculate_confidence(self, detector_conf, ocr_conf, text):
        length_penalty = 1.0 if 4 <= len(text) <= 10 else 0.5
        final_conf = (detector_conf * 0.4 + ocr_conf * 0.6) * length_penalty
        if final_conf > 0.8:
            status = "ACCEPTED"
        elif final_conf > 0.5:
            status = "MANUAL_VERIFICATION_REQUIRED"
        else:
            status = "UNKNOWN"
        return final_conf, status
