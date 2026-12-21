"""Tokenizer correctness per script."""

import unicodedata

from polyrag import token_texts, tokenize
from polyrag.tokenizer import ARABIC, DEVANAGARI, LATIN, detect_script


def test_urdu_tokens_preserved():
    tokens = token_texts("مون سون کی بارشوں سے پانی کھڑا ہو گیا۔")
    assert tokens == ["مون", "سون", "کی", "بارشوں", "سے", "پانی", "کھڑا", "ہو", "گیا"]


def test_urdu_punctuation_separates():
    # Urdu comma ،, question mark ؟ and full stop ۔ are separators, not token parts.
    tokens = token_texts("کیا بارش ہوئی؟ جی ہاں، بہت بارش ہوئی۔")
    assert "؟" not in "".join(tokens)
    assert "،" not in "".join(tokens)
    assert tokens[0] == "کیا"
    assert "بارش" in tokens


def test_urdu_combining_marks_not_split():
    # Diacritic (zabar) must stay attached to its base letter.
    tokens = token_texts("بَارش")
    assert len(tokens) == 1
    assert tokens[0].startswith("ب")


def test_urdu_zwnj_keeps_token_whole():
    # ZWNJ (U+200C) inside a word must not split the token.
    word = "می‌خواهم"  # contains ZWNJ
    tokens = token_texts(word)
    assert len(tokens) == 1


def test_arabic_variants_fold_to_urdu():
    # Arabic ي (U+064A) and ك (U+0643) fold to Urdu ی (U+06CC) and ک (U+06A9).
    arabic_spelling = "بجلي كي"  # written with Arabic yeh/kaf
    tokens = token_texts(arabic_spelling)
    assert tokens == ["بجلی", "کی"]


def test_tatweel_removed():
    tokens = token_texts("بارش" + "ـ" + "یں")
    assert "ـ" not in tokens[0]


def test_urdu_digits_fold_to_ascii():
    assert token_texts("سال ۲۰۲۶") == ["سال", "2026"]


def test_hindi_tokens_preserved():
    tokens = token_texts("मानसून की बारिश से पानी भर गया।")
    assert tokens == ["मानसून", "की", "बारिश", "से", "पानी", "भर", "गया"]


def test_hindi_matras_not_split():
    # क्ष conjunct and matras stay inside one token.
    tokens = token_texts("परीक्षाएं")
    assert tokens == ["परीक्षाएं"]


def test_hindi_danda_separates():
    tokens = token_texts("पानी भर गया। लोग परेशान हैं।")
    assert "।" not in "".join(tokens)
    assert tokens == ["पानी", "भर", "गया", "लोग", "परेशान", "हैं"]


def test_hindi_digits_fold_to_ascii():
    assert token_texts("साल २०२६") == ["साल", "2026"]


def test_nfc_normalization_equivalence():
    composed = "café"  # single codepoint é
    decomposed = unicodedata.normalize("NFD", composed)
    assert token_texts(composed) == token_texts(decomposed) == ["cafe"]


def test_latin_lowercased_and_accents_folded():
    assert token_texts("Café MONSOON Rain") == ["cafe", "monsoon", "rain"]


def test_english_punctuation_separates():
    assert token_texts("Rain, flooded streets! Really?") == ["rain", "flooded", "streets", "really"]


def test_script_detection_per_token():
    tokens = tokenize("بارش बारिश rain")
    assert [t.script for t in tokens] == [ARABIC, DEVANAGARI, LATIN]


def test_mixed_script_sentence():
    tokens = tokenize("مون سون monsoon मानसून")
    assert [t.text for t in tokens] == ["مون", "سون", "monsoon", "मानसून"]


def test_empty_and_punctuation_only_input():
    assert tokenize("") == []
    assert tokenize("... ؟؟ ।।") == []


def test_detect_script_digits_other():
    assert detect_script("2026") == "other"
