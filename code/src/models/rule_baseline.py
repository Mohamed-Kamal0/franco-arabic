"""Lightweight deterministic rule-based Franco-to-Arabic phonetic baseline for academic comparison.

Intentionally concise and transparent (zero external corpora, zero training required).
Provides an interpretable lower-bound reference in the automatic leaderboard alongside
character-level neural Transformers, demonstrating why learned contextual modeling is required
for ambiguous Arabizi spellings, omitted vowels, and English loanword phonetics.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from ..data.normalization import basic_unicode_clean

# Compact core Egyptian function-word & Arabizi exception table (strictly phonetic, never translation)
_CORE_LEXICON: Dict[str, str] = {
    "ana": "أنا",
    "enta": "أنت",
    "enty": "أنتي",
    "enti": "أنتي",
    "howa": "هو",
    "heya": "هي",
    "ehna": "إحنا",
    "e7na": "إحنا",
    "ento": "أنتو",
    "homma": "هم",
    "homa": "هم",
    "dah": "ده",
    "da": "ده",
    "de": "دي",
    "di": "دي",
    "dee": "دي",
    "dol": "دول",
    "dool": "دول",
    "mesh": "مش",
    "mosh": "مش",
    "msh": "مش",
    "fe": "في",
    "fi": "في",
    "fee": "في",
    "fel": "في ال",
    "men": "من",
    "mn": "من",
    "3ala": "على",
    "3la": "على",
    "3an": "عن",
    "3ashan": "عشان",
    "3shan": "عشان",
    "elly": "اللي",
    "elli": "اللي",
    "ely": "اللي",
    "ellie": "اللي",
    "w": "و",
    "we": "و",
    "wa": "و",
    "ya": "يا",
    "aw": "أو",
    "bas": "بس",
    "bs": "بس",
    "keda": "كده",
    "kda": "كده",
    "kaman": "كمان",
    "kman": "كمان",
    "gedan": "جداً",
    "gdn": "جداً",
    "geddan": "جداً",
    "eh": "إيه",
    "eih": "إيه",
    "leh": "ليه",
    "leih": "ليه",
    "fen": "فين",
    "fein": "فين",
    "emta": "إمتى",
    "ezay": "إزاي",
    "ezzay": "إزاي",
    "el": "ال",
    "al": "ال",
    "in": "إن",
    "en": "إن",
    "la": "لا",
    "la2": "لأ",
    "la2a": "لأ",
    "aywa": "أيوة",
    "ah": "آه",
    "ma3": "مع",
    "ma3a": "مع",
    "ma": "ما",
    "law": "لو",
    "kol": "كل",
    "koll": "كل",
    "ba3d": "بعد",
    "abl": "قبل",
    "2abl": "قبل",
    "3and": "عند",
    "3andy": "عندي",
    "3andi": "عندي",
    "3andak": "عندك",
    "3ayez": "عايز",
    "3ayz": "عايز",
    "3aiz": "عايز",
    "3aref": "عارف",
    "3arf": "عارف",
    "5alas": "خلاص",
    "khalas": "خلاص",
    "7abibi": "حبيبي",
    "7abiby": "حبيبي",
    "7aga": "حاجة",
    "delwa2ty": "دلوقتي",
    "dlwa2ty": "دلوقتي",
    "bokra": "بكرة",
    "naharda": "النهاردة",
    "elnaharda": "النهاردة",
    "shokran": "شكراً",
    "salam": "سلام",
    "momken": "ممكن",
    "mumken": "ممكن",
    "tamam": "تمام",
    "tmam": "تمام",
    "kwayes": "كويس",
    "kways": "كويس",
    "sa3b": "صعب",
    "sahl": "سهل",
    "wallahi": "والله",
    "walahi": "والله",
    "inshallah": "إن شاء الله",
    "nshallah": "إن شاء الله",
}

# Ordered multi-character Franco phonetic rewrite rules
_MULTI_RULES = (
    ("tion", "شن"),
    ("sion", "جن"),
    ("ough", "و"),
    ("igh", "اي"),
    ("tch", "تش"),
    ("3'", "غ"),
    ("7'", "خ"),
    ("6'", "ظ"),
    ("5'", "خ"),
    ("9'", "ض"),
    ("sh", "ش"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("ch", "ش"),
    ("ph", "ف"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("zh", "ظ"),
    ("aa", "ا"),
    ("ee", "ي"),
    ("oo", "و"),
    ("ou", "و"),
    ("ow", "و"),
    ("aw", "و"),
    ("ay", "اي"),
    ("ey", "ي"),
    ("ai", "اي"),
    ("ei", "ي"),
    ("ie", "ي"),
    ("ck", "ك"),
    ("qu", "كو"),
    ("ll", "ل"),
    ("ss", "س"),
    ("tt", "ت"),
    ("dd", "د"),
    ("mm", "م"),
    ("nn", "ن"),
    ("rr", "ر"),
    ("bb", "ب"),
    ("pp", "ب"),
    ("ff", "ف"),
    ("gg", "ج"),
    ("kk", "ك"),
)

_SINGLE_MAP: Dict[str, str] = {
    "2": "ق",
    "3": "ع",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "غ",
    "9": "ص",
    "b": "ب",
    "c": "ك",
    "d": "د",
    "f": "ف",
    "g": "ج",
    "h": "ه",
    "j": "ج",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "p": "ب",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "v": "ف",
    "w": "و",
    "x": "كس",
    "y": "ي",
    "z": "ز",
    "a": "ا",
    "e": "ي",
    "i": "ي",
    "o": "و",
    "u": "و",
}

_TOKEN_RX = re.compile(r"([A-Za-z0-9']+|[؟?!.,:;()\-\"\[\]\s]+|[^\s])")
_PURE_NUMBER_RX = re.compile(r"^\d+(?:[.,:/-]\d+)*$")
_PUNCT_MAP = {"?": "؟", ",": "،", ";": "؛"}


def _transliterate_word(raw_word: str) -> str:
    # Preserve genuine numbers verbatim (e.g. 2026, 10, 1995)
    if _PURE_NUMBER_RX.match(raw_word):
        return raw_word
    # Preserve words already in Arabic script
    if any("\u0600" <= ch <= "\u06FF" for ch in raw_word):
        return raw_word

    w = raw_word.lower()
    if w in _CORE_LEXICON:
        return _CORE_LEXICON[w]

    out: List[str] = []
    # Handle definite article prefix el- / al- / el...
    if len(w) >= 4 and (w.startswith("el") or w.startswith("al")) and w[2] not in "aeiou":
        out.append("ال")
        w = w[2:]
        if w in _CORE_LEXICON:
            out.append(_CORE_LEXICON[w])
            return "".join(out)

    n = len(w)
    i = 0
    while i < n:
        # Word-initial vowels -> Alef
        if i == 0 and w[i] in "aeiou":
            if w.startswith("el") and n >= 4:
                out.append("ال")
                i += 2
                continue
            out.append("أ" if w[i] in "aou" else "إ")
            i += 1
            continue
        # Word-initial 2 -> أ (hamza/glottal) instead of ق when followed by vowel
        if i == 0 and w[i] == "2" and n > 1 and w[1] in "aeiou":
            out.append("أ")
            i += 1
            continue

        matched = False
        for pat, repl in _MULTI_RULES:
            if w.startswith(pat, i):
                # Drop trailing silent 'e' before rule check
                out.append(repl)
                i += len(pat)
                matched = True
                break
        if matched:
            continue

        ch = w[i]
        # Soft 'c' before e/i/y -> س
        if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
            out.append("س")
            i += 1
            continue
        # Final 'a' often maps to ة/ا; final 'e' is often silent in English loanwords or ي in Franco
        if i == n - 1 and ch == "e" and n >= 4 and w[i - 1] not in "aeiou":
            i += 1
            continue
        # Omit medial short 'e'/'i' when sandwiched between consonants (Egyptian short vowel omission)
        if 0 < i < n - 1 and ch in "e" and w[i - 1] not in "aeiou" and w[i + 1] not in "aeiou":
            i += 1
            continue
        if ch == "'":
            i += 1
            continue
        out.append(_SINGLE_MAP.get(ch, ch))
        i += 1

    return "".join(out)


class RuleBasedPhoneticBaseline:
    """Fast, zero-parameter rule-based phonetic baseline for academic benchmarking."""

    arch_name = "rule_based_phonetic"
    word = staticmethod(_transliterate_word)

    def transliterate_line(self, text: str) -> str:
        s = basic_unicode_clean(text or "")
        if not s:
            return ""
        # Handle explicit hyphenated clitics like el-gam3a -> el + gam3a
        s = re.sub(r"(?i)\b(el|al|w|b|f|l)-([A-Za-z0-9]+)", r"\1\2", s)
        tokens = _TOKEN_RX.findall(s)
        out: List[str] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            # Merge standalone definite article "el " + next word -> "ال<word>"
            if (
                tok.lower() in ("el", "al")
                and i + 2 < len(tokens)
                and tokens[i + 1] == " "
                and re.fullmatch(r"[A-Za-z0-9']+", tokens[i + 2])
                and not _PURE_NUMBER_RX.match(tokens[i + 2])
            ):
                out.append("ال" + self.word(tokens[i + 2]))
                i += 3
                continue
            if re.fullmatch(r"[A-Za-z0-9']+", tok):
                out.append(self.word(tok))
            else:
                out.append("".join(_PUNCT_MAP.get(c, c) for c in tok))
            i += 1
        return "".join(out)

    def transliterate_document(self, text: str) -> str:
        parts = re.split(r"(\r\n|\r|\n)", text or "")
        return "".join(
            "\n" if p in ("\n", "\r", "\r\n") else self.transliterate_line(p)
            for p in parts
        )

    def transliterate_batch(self, docs: Sequence[str]) -> List[str]:
        return [self.transliterate_document(d) for d in docs]


class StatisticalBackoffBaseline(RuleBasedPhoneticBaseline):
    """Use the exported word and context-dependent emission tables from the training partition."""
    arch_name = "statistical_backoff"

    def __init__(self, stats):
        self.stats = stats

    def word(self, raw):
        from ..data.phonetic import PHONETIC_UNITS_RX
        word = raw.lower()
        if word.isdigit() or word in _CORE_LEXICON:
            return _transliterate_word(raw)
        prior = self.stats.word_prior.get(word, {})
        if prior and max(prior.values()) >= 0.8:
            return max(prior, key=prior.get)
        units = PHONETIC_UNITS_RX.findall(word)
        padded = ["^", *units, "$"]
        emissions = []
        for i, unit in enumerate(units):
            context = "|".join(padded[i:i+3])
            votes = self.stats.ctx_logp.get(context) or self.stats.uni_logp.get(unit)
            if not votes:
                return _transliterate_word(raw)
            emissions.append(max(votes, key=votes.get))
        return "".join(emissions) or _transliterate_word(raw)
