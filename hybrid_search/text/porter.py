"""Porter gövdeleme (stemming) algoritması, sıfırdan.

Kaynak: M. F. Porter, "An algorithm for suffix stripping", Program 14(3), 1980.
Yazarın sonradan kendi sürümüne eklediği iki düzeltme (bli -> ble, logi -> log)
burada da uygulanmıştır.

Temel fikir: her kelime [C](VC)^m[V] biçiminde yazılabilir. C ünsüz grubu,
V ünlü grubudur. m ("ölçü") kabaca hece sayısıdır. Bir ek, ancak geriye kalan
gövde yeterince uzunsa (ör. m > 0) atılır. Bu yüzden "relational" -> "relat"
olurken "rational" -> "ration" olur ama "sing" kelimesinden "ing" atılmaz.
"""

from __future__ import annotations

from collections.abc import Callable

_VOWELS = "aeiou"

# (ek, yerine gelecek ek) çiftleri. Listede ilk eşleşen ek uygulanır; bu yüzden
# birbirinin sonu olan eklerde uzun olan önce yazılır (ör. "ational", "tional").
_STEP2_RULES = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("bli", "ble"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
    ("logi", "log"),
)
_STEP3_RULES = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
)
_STEP4_SUFFIXES = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
    "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


class PorterStemmer:
    """İngilizce kelimeleri gövdelerine indirger."""

    def stem(self, word: str) -> str:
        """Küçük harfli bir kelimenin gövdesini döner."""
        # Kısa kelimeler ve harf dışı karakter içeren terimler (p53, il2, β)
        # olduğu gibi bırakılır; bunlarda ek aramak anlamı bozar.
        if len(word) <= 2 or not (word.isascii() and word.isalpha()):
            return word

        for step in (
            self._step1a, self._step1b, self._step1c,
            self._step2, self._step3, self._step4,
            self._step5a, self._step5b,
        ):
            word = step(word)
        return word

    # --- Adımlar -----------------------------------------------------------

    @staticmethod
    def _step1a(word: str) -> str:
        """Çoğul ekleri: caresses -> caress, ponies -> poni, cats -> cat."""
        if word.endswith("sses") or word.endswith("ies"):
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word

    def _step1b(self, word: str) -> str:
        """-eed, -ed, -ing: agreed -> agree, plastered -> plaster."""
        if word.endswith("eed"):
            return word[:-1] if _measure(word[:-3]) > 0 else word

        for suffix in ("ed", "ing"):
            if word.endswith(suffix):
                stem = word[: -len(suffix)]
                return self._restore_ending(stem) if _has_vowel(stem) else word
        return word

    @staticmethod
    def _restore_ending(stem: str) -> str:
        """-ed/-ing atıldıktan sonra gövdenin sonunu düzeltir."""
        if stem.endswith(("at", "bl", "iz")):
            return stem + "e"  # conflat(ed) -> conflate
        if _ends_double_consonant(stem) and stem[-1] not in "lsz":
            return stem[:-1]  # hopp(ing) -> hop
        if _measure(stem) == 1 and _ends_cvc(stem):
            return stem + "e"  # fil(ing) -> file
        return stem

    @staticmethod
    def _step1c(word: str) -> str:
        """Sondaki y -> i: happy -> happi."""
        if word.endswith("y") and _has_vowel(word[:-1]):
            return word[:-1] + "i"
        return word

    @staticmethod
    def _step2(word: str) -> str:
        return _replace_suffix(word, _STEP2_RULES, lambda stem: _measure(stem) > 0)

    @staticmethod
    def _step3(word: str) -> str:
        return _replace_suffix(word, _STEP3_RULES, lambda stem: _measure(stem) > 0)

    @staticmethod
    def _step4(word: str) -> str:
        """Uzun gövdelerdeki ekleri tamamen atar: adjustment -> adjust."""
        for suffix in _STEP4_SUFFIXES:
            if word.endswith(suffix):
                stem = word[: -len(suffix)]
                if suffix == "ion" and not stem.endswith(("s", "t")):
                    return word
                return stem if _measure(stem) > 1 else word
        return word

    @staticmethod
    def _step5a(word: str) -> str:
        """Sondaki sessiz e: probate -> probat, ama rate -> rate."""
        if word.endswith("e"):
            stem = word[:-1]
            measure = _measure(stem)
            if measure > 1 or (measure == 1 and not _ends_cvc(stem)):
                return stem
        return word

    @staticmethod
    def _step5b(word: str) -> str:
        """Sondaki çift l: controll -> control."""
        if word.endswith("ll") and _measure(word) > 1:
            return word[:-1]
        return word


# --- Yardımcı fonksiyonlar ---------------------------------------------------


def _is_consonant(word: str, i: int) -> bool:
    """y harfi, kelime başındaysa veya ünlüden sonra geliyorsa ünsüz sayılır."""
    if word[i] in _VOWELS:
        return False
    if word[i] == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Gövdedeki ünlü -> ünsüz geçişlerinin sayısı (m)."""
    count = 0
    previous_is_vowel = False
    for i in range(len(stem)):
        is_vowel = not _is_consonant(stem, i)
        if previous_is_vowel and not is_vowel:
            count += 1
        previous_is_vowel = is_vowel
    return count


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(stem: str) -> bool:
    return (
        len(stem) >= 2 and stem[-1] == stem[-2] and _is_consonant(stem, len(stem) - 1)
    )


def _ends_cvc(stem: str) -> bool:
    """Gövde ünsüz-ünlü-ünsüz ile bitiyor ve son harf w, x, y değil mi?"""
    last = len(stem) - 1
    return (
        len(stem) >= 3
        and _is_consonant(stem, last)
        and not _is_consonant(stem, last - 1)
        and _is_consonant(stem, last - 2)
        and stem[-1] not in "wxy"
    )


def _replace_suffix(
    word: str,
    rules: tuple[tuple[str, str], ...],
    condition: Callable[[str], bool],
) -> str:
    """Eşleşen ilk eki, gövde koşulu sağlıyorsa değiştirir."""
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            return stem + replacement if condition(stem) else word
    return word
