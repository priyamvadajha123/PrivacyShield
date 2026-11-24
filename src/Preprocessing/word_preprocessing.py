
"""
Tokenization and vocabulary building utilities for PrivacyShield.
"""

import re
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
    """
    Align character-level PII annotations with word-level tokens
    using BIO labels.

    Returns:
        tokens: List of tokens.
        labels: BIO label for each token.
        skipped_spans: Number of annotations that could not be aligned.
    """

    tokens, offsets = tokenize_with_offsets(text)
    labels = ["O"] * len(tokens)

    skipped_spans = 0
    accepted_spans = []

    for span in sorted(
        parsed_spans,
        key=lambda s: (s["start"], s["end"])
    ):
        start = span["start"]
        end = span["end"]
        entity_type = span["label"]

        # Validate character positions
        if not (0 <= start < end <= len(text)):
            skipped_spans += 1
            continue

        # Skip conflicting overlapping annotations
        if any(
            start < prev_end and end > prev_start
            for prev_start, prev_end in accepted_spans
        ):
            skipped_spans += 1
            continue

        # Find tokens that intersect the annotation
        token_indices = [
            i for i, (t_start, t_end) in enumerate(offsets)
            if t_start < end and t_end > start
        ]

        if not token_indices:
            skipped_spans += 1
            continue

        # Prevent assigning two labels to the same token
        if any(labels[i] != "O" for i in token_indices):
            skipped_spans += 1
            continue

        # Assign BIO labels
        for j, i in enumerate(token_indices):
            prefix = "B" if j == 0 else "I"
            labels[i] = f"{prefix}-{entity_type}"

        accepted_spans.append((start, end))

    return tokens, labels, skipped_spans

