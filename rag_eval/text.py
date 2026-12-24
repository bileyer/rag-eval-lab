import re
from typing import Iterable, Set

_ALNUM_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCT_RE = re.compile(r"[\s，。！？；：、,.!?;:\"'“”‘’（）()【】\[\]<>《》—\-_/\\]+")


def char_ngrams(text: str, n: int = 2) -> Set[str]:
    """Character n-grams over the CJK portion, useful for small Chinese datasets."""
    clean = "".join(_CJK_RE.findall(text.lower()))
    if not clean:
        return set()
    if len(clean) < n:
        return {clean}
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def tokenize(text: str) -> list[str]:
    """A dependency-free tokenizer for mixed Chinese/English technical text."""
    text = text.lower()
    tokens = _ALNUM_RE.findall(text)
    tokens.extend(char_ngrams(text, 2))
    return tokens


def normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", text.lower())


def char_f1(prediction: str, reference: str, n: int = 2) -> float:
    """Soft character-bigram F1 for a short extractive Chinese answer."""
    pred = char_ngrams(prediction, n)
    ref = char_ngrams(reference, n)
    if not pred or not ref:
        return 0.0
    overlap = len(pred & ref)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
