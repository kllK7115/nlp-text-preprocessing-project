"""Demonstrate task-aware normalization and train-only tokenization."""

import json
import re
from collections import Counter
from pathlib import Path

TRAIN = (
    ("nlp", "models", "learn", "from", "text"),
    ("text", "models", "need", "data"),
    ("data", "quality", "matters"),
)
TEST = ("new", "models", "process", "multilingual", "text")
END = "</w>"
UNKNOWN = "<UNK>"
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
ORDER = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)
ARABIC_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})


def normalize_arabic(text):
    text = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", text)
    return " ".join(text.translate(ARABIC_VARIANTS).split())


def merge_pair(symbols, pair):
    output = []
    offset = 0
    while offset < len(symbols):
        if tuple(symbols[offset:offset + 2]) == pair:
            output.append("".join(pair))
            offset += 2
        else:
            output.append(symbols[offset])
            offset += 1
    return tuple(output)


def fit_bpe(documents, max_merges=12):
    counts = Counter(tuple(word) + (END,) for doc in documents for word in doc)
    alphabet = {symbol for word in counts for symbol in word}
    merges = []
    for _ in range(max_merges):
        pairs = Counter()
        for symbols, count in counts.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        pair = min(pairs, key=lambda item: (-pairs[item], item))
        if pairs[pair] < 2:
            break
        merges.append(pair)
        updated = Counter()
        for symbols, count in counts.items():
            updated[merge_pair(symbols, pair)] += count
        counts = updated
    return alphabet, merges


def encode(word, alphabet, merges):
    symbols = tuple(char if char in alphabet else UNKNOWN for char in word) + (END,)
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return symbols


def run():
    tokens = sorted({word for doc in TRAIN for word in doc})
    vocab = {UNKNOWN: 0, **{word: i for i, word in enumerate(tokens, start=1)}}
    alphabet, merges = fit_bpe(TRAIN)
    test = [{"token": word, "id": vocab.get(word, 0),
             "out_of_vocabulary": word not in vocab,
             "subword_pieces": encode(word, alphabet, merges)}
            for word in TEST]
    sample = "للاستفسار عن طلب ORD-1234 راسل demo@example.com"
    return {
        "word_vocab": vocab,
        "test_tokens": test,
        "word_oov_count": sum(row["out_of_vocabulary"] for row in test),
        "bpe_merges": merges,
        "unseen_word_with_known_characters": {
            "word": "textdata", "pieces": encode("textdata", alphabet, merges),
        },
        "normalization_example": normalize_arabic("إِلـى   الآن"),
        "task_aware_example": {
            "order_ids_for_routing": ORDER.findall(sample),
            "privacy_export": ORDER.sub("<ORDER_ID>", EMAIL.sub("<EMAIL>", sample)),
        },
    }


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "results" / "demonstration.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run(), ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
