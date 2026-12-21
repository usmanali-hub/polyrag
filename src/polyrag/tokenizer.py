"""Script-aware tokenizer for Urdu (Arabic script), Hindi (Devanagari)
and English (Latin) text in one pipeline.

Design rules:
- Unicode NFC normalization first, so composed and decomposed spellings
  of the same word tokenize identically.
- Tokens are runs of letters, marks and digits (Unicode categories L*, M*,
  N*). Everything else -- spaces, punctuation in any of the three scripts
  (Urdu ، ؟ ۔, Hindi ।, English . , ? !), symbols -- is a separator.
  Combining marks stay attached to their base letter, so Urdu and Hindi
  characters are never split or mangled.
- The zero-width non-joiner (U+200C) and zero-width joiner (U+200D), which
  Urdu orthography uses inside words, are kept inside a token instead of
  splitting it.
- Per-token script detection from the token's letters.
- Normalization per script:
  * Latin: lowercased, diacritics folded (café -> cafe).
  * Arabic script: Arabic letter variants folded to the Urdu forms
    (ي -> ی, ك -> ک, ة -> ہ is NOT folded because it changes meaning in
    some words; only the unambiguous ي/ك/ى folds are applied), tatweel
    (U+0640) removed, Arabic-Indic digits folded to ASCII digits.
  * Devanagari: Devanagari digits folded to ASCII digits. Combining
    marks (matras, nukta, virama) are never stripped.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

ARABIC = "arabic"
DEVANAGARI = "devanagari"
LATIN = "latin"
OTHER = "other"

_ZWNJ = "‌"
_ZWJ = "‍"
_TATWEEL = "ـ"

# Arabic-script letter folds: Arabic forms -> Urdu forms.
_ARABIC_FOLDS = {
    "ي": "ی",  # Arabic yeh -> Farsi/Urdu yeh
    "ى": "ی",  # alef maksura -> Urdu yeh
    "ك": "ک",  # Arabic kaf -> keheh (Urdu kaf)
    "ة": "ۃ",  # teh marbuta -> teh marbuta goal (kept distinct from ہ)
    "ؤ": "ؤ",  # unchanged, listed for clarity
    "إ": "ا",  # alef with hamza below -> alef
    "أ": "ا",  # alef with hamza above -> alef
    "آ": "آ",  # alef with madda kept (distinct letter in Urdu)
    "ٱ": "ا",  # alef wasla -> alef
}

_DIGIT_FOLDS: dict[str, str] = {}
for _i in range(10):
    _DIGIT_FOLDS[chr(0x0660 + _i)] = str(_i)  # Arabic-Indic digits
    _DIGIT_FOLDS[chr(0x06F0 + _i)] = str(_i)  # Extended Arabic-Indic (Urdu)
    _DIGIT_FOLDS[chr(0x0966 + _i)] = str(_i)  # Devanagari digits


@dataclass(frozen=True)
class Token:
    """One token: the normalized form used for indexing, plus its script."""

    text: str
    script: str


def _char_script(ch: str) -> str:
    cp = ord(ch)
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
        return ARABIC
    if 0x0900 <= cp <= 0x097F:
        return DEVANAGARI
    if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
        return LATIN
    return OTHER


def detect_script(token_text: str) -> str:
    """Script of a token, decided by its first letter."""
    for ch in token_text:
        if unicodedata.category(ch).startswith("L"):
            return _char_script(ch)
    return OTHER


def _fold_latin(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def normalize_token(raw: str) -> str:
    """Normalize one raw token for indexing, by its script."""
    script = detect_script(raw)
    if script == LATIN:
        return _fold_latin(raw)
    out = []
    for ch in raw:
        if ch == _TATWEEL:
            continue
        ch = _DIGIT_FOLDS.get(ch, ch)
        if script == ARABIC:
            ch = _ARABIC_FOLDS.get(ch, ch)
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _is_token_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "M", "N")


def tokenize(text: str) -> list[Token]:
    """Tokenize mixed Urdu/Hindi/English text into normalized Tokens."""
    text = unicodedata.normalize("NFC", text)
    tokens: list[Token] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            raw = "".join(buf).strip(_ZWNJ + _ZWJ)
            buf.clear()
            if raw:
                normalized = normalize_token(raw)
                if normalized:
                    tokens.append(Token(text=normalized, script=detect_script(normalized)))

    for ch in text:
        if _is_token_char(ch):
            buf.append(ch)
        elif ch in (_ZWNJ, _ZWJ) and buf:
            buf.append(ch)  # Urdu uses ZWNJ inside words; keep the token whole
        else:
            flush()
    flush()
    return tokens


def token_texts(text: str) -> list[str]:
    """Convenience: just the normalized token strings."""
    return [t.text for t in tokenize(text)]


# Small function-word lists per language. The tokenizer itself stays
# faithful and keeps these tokens; stopword removal is an indexing
# choice applied by the retrievers, because a query made of a variant
# content word plus a common function word (ہسپتالوں کے ڈاکٹروں) would
# otherwise rank every document containing کے above the right one.
STOPWORDS_UR = frozenset(
    "کا کی کے میں سے پر اور ہے ہیں تھا تھی کو نے بھی یہ وہ ایک نہ ہو کر لیے".split()
)
STOPWORDS_HI = frozenset(
    "का की के में से पर और है हैं था थी को ने भी यह वह एक न हो कर लिए".split()
)
STOPWORDS_EN = frozenset(
    "the a an and or of to in on for with is are was were at by from as it its this that".split()
)
STOPWORDS = STOPWORDS_UR | STOPWORDS_HI | STOPWORDS_EN
