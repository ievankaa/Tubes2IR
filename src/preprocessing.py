import re
from typing import Iterable, List

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is",
    "it", "its", "of", "on", "that", "the", "to", "was", "were", "will", "with", "this", "these",
    "those", "or", "not", "but", "if", "then", "than", "so", "such", "into", "their", "they", "them",
    "his", "her", "we", "our", "you", "your", "i", "me", "my", "can", "could", "should", "would",
    "may", "might", "also", "about", "between", "within", "without", "after", "before", "over",
    "under", "more", "most", "less", "least", "both", "each", "other", "same", "when", "where", "how",
    "what", "which", "who", "whom", "why", "there", "here", "all", "any", "some", "no", "yes",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")


def simple_stem(token: str) -> str:
    """A compact rule-based English stemmer implemented without NLP libraries.

    It is intentionally simple because the assignment requires implementing the IR logic from scratch.
    The rules reduce common suffixes while avoiding overly aggressive truncation of short words.
    """
    token = token.lower()

    replacements = [
        ("ational", "ate"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
        ("ization", "ize"), ("tional", "tion"), ("biliti", "ble"), ("icate", "ic"),
        ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ness", ""),
        ("ment", ""),
    ]
    for suffix, replacement in replacements:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement

    suffixes = ["ingly", "edly", "ing", "edly", "ed", "ly", "ies", "es", "s"]
    for suffix in suffixes:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> List[str]:
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    tokens: List[str] = []
    for token in raw_tokens:
        token = token.replace("'s", "")
        if token in STOPWORDS or len(token) < 2:
            continue
        stemmed = simple_stem(token)
        if stemmed and stemmed not in STOPWORDS and len(stemmed) >= 2:
            tokens.append(stemmed)
    return tokens


def preprocess_many(texts: Iterable[str]) -> List[List[str]]:
    return [tokenize(text) for text in texts]