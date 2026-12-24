import re
from typing import Any, Dict, List

from .text import char_f1, char_ngrams, exact_match

_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?；;])")


def split_sentences(text: str) -> List[str]:
    return [part.strip() for part in _SENTENCE_BREAK.split(text) if part.strip()]


def extract_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    max_sentences: int = 2,
) -> str:
    """A deterministic extractive baseline for offline smoke tests.

    This is deliberately simple. It is not an LLM and should not be presented as
    a production generation module. It exists so the repository can run and
    demonstrate answer-level scoring without an API key.
    """
    question_grams = char_ngrams(question)
    candidates = []
    for chunk_rank, chunk in enumerate(retrieved_chunks, start=1):
        for sentence_rank, sentence in enumerate(split_sentences(chunk.get("text", ""))):
            sentence_grams = char_ngrams(sentence)
            overlap = len(question_grams & sentence_grams)
            score = overlap / max(1, len(question_grams))
            score += 0.01 / chunk_rank + 0.001 / (sentence_rank + 1)
            candidates.append((score, sentence_rank, sentence))

    if not candidates:
        return ""

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_sentences]
    selected.sort(key=lambda item: item[1])
    return "".join(sentence for _, _, sentence in selected)


def score_answer(prediction: str, reference: str) -> Dict[str, float]:
    return {
        "char_f1": char_f1(prediction, reference),
        "exact_match": exact_match(prediction, reference),
    }
