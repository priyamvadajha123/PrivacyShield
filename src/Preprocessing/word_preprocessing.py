
"""
Tokenization and vocabulary building utilities for PrivacyShield.
"""

import re
from bisect import bisect_left, bisect_right
from collections import Counter

TOKEN_PATTERN = re.compile(r"[^\W_]+|_|[^\w\s]")

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def tokenize_with_offsets(text):
    """
    Tokenizes raw text into word tokens while tracking exact character offsets.

    Args:
        text (str): Raw input document.

    Returns:
        tokens (List[str]): Extracted tokens.
        offsets (List[Tuple[int, int]]): (start_char, end_char)
            offsets for each token.
    """
    tokens = []
    offsets = []

    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(match.group())
        offsets.append((match.start(), match.end()))

    return tokens, offsets


def build_vocab(texts, min_freq=2, max_vocab_size=None):
    """
    Builds vocabulary dictionaries from an iterable of raw texts.

    Args:
        texts (Iterable[str]): Document texts.
        min_freq (int): Minimum occurrence count to retain word.
        max_vocab_size (int, optional): Cap on vocabulary size.

    Returns:
        word2idx (dict): Token string to integer ID mapping
            (<PAD>: 0, <UNK>: 1).
        idx2word (dict): Integer ID to token string mapping.
    """
    word_freq = Counter()

    for text in texts:
        tokens, _ = tokenize_with_offsets(text)
        word_freq.update([t.lower() for t in tokens])

    word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}

    for word, count in word_freq.most_common(max_vocab_size):
        if count >= min_freq and word not in word2idx:
            word2idx[word] = len(word2idx)

    idx2word = {i: w for w, i in word2idx.items()}

    return word2idx, idx2word


def align_word_bio(text, parsed_spans):
    """Return tokens, BIO labels and skipped count for existing callers."""
    tokens, _, labels, outcomes = align_word_bio_with_offsets(text, parsed_spans)
    skipped = sum(status not in {"exact", "partial_boundary"} for _, status in outcomes)
    return tokens, labels, skipped


def align_word_bio_with_offsets(text, parsed_spans):
    """Return tokens, offsets, BIO labels and (entity type, outcome) per annotation.

    Process annotations by start and end offset. The first accepted annotation
    owns each token. Assign BIO to intersecting tokens, recording any change
    in either boundary, including whitespace trims.
    """
    tokens, offsets = tokenize_with_offsets(text)
    labels = ["O"] * len(tokens)
    token_starts = [start for start, _ in offsets]
    token_ends = [end for _, end in offsets]
    outcomes = []
    last_accepted_end = 0

    for span in sorted(parsed_spans, key=lambda s: (s["start"], s["end"])):
        start, end, entity_type = span["start"], span["end"], span["label"]
        if not (0 <= start < end <= len(text)):
            status = "invalid_offsets"
        elif start < last_accepted_end:
            status = "overlapping_annotation"
        else:
            first = bisect_right(token_ends, start)
            stop = bisect_left(token_starts, end)
            if first >= stop:
                status = "no_intersecting_token"
            elif labels[first] != "O":
                status = "token_conflict"
            else:
                labels[first] = f"B-{entity_type}"
                for i in range(first + 1, stop):
                    labels[i] = f"I-{entity_type}"
                last_accepted_end = end
                aligned = (offsets[first][0], offsets[stop - 1][1])
                status = "exact" if aligned == (start, end) else "partial_boundary"
        outcomes.append((entity_type, status))

    return tokens, offsets, labels, outcomes
