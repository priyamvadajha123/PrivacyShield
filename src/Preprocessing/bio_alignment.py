
def align_spans_to_bio(text, parsed_spans, tokenizer, max_length=512):
    """
    Convert character-level PII annotations into token-level BIO labels.

    Uses a Hugging Face fast tokenizer with character offset mappings.

    Args:
        text: Original document text.
        parsed_spans: List of annotations with start, end, and label.
        tokenizer: Hugging Face fast tokenizer.
        max_length: Maximum model sequence length.

    Returns:
        Tokenizer encoding containing BIO labels and diagnostics.
    """

    # Step 1: Tokenize text and retrieve character offsets
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=False,
        padding=False
    )

    offsets = encoding["offset_mapping"]
    special_mask = encoding["special_tokens_mask"]

    # Step 2: Initialize labels
    # O = Non-PII token
    # -100 = Special token ignored during training
    labels = [
        -100 if special else "O"
        for special in special_mask
    ]

    skipped_spans = 0
    partial_boundary_matches = 0
    accepted_spans = []

    # Step 3: Sort annotations by start position
    sorted_spans = sorted(
        parsed_spans,
        key=lambda s: (s["start"], s["end"])
    )

    for span in sorted_spans:
        start = span["start"]
        end = span["end"]
        entity_type = span["label"]

        # Step 4: Validate annotation boundaries
        if not (0 <= start < end <= len(text)):
            skipped_spans += 1
            continue

        # Step 5: Prevent overlapping entity annotations
        if any(
            start < prev_end and end > prev_start
            for prev_start, prev_end in accepted_spans
        ):
            skipped_spans += 1
            continue

        # Step 6: Find tokens intersecting the entity
        token_indices = [
            i for i, (t_start, t_end) in enumerate(offsets)
            if not special_mask[i]
            and t_start < t_end
            and t_start < end
            and t_end > start
        ]

        if not token_indices:
            skipped_spans += 1
            continue

        # Step 7: Avoid assigning conflicting labels
        if any(labels[i] != "O" for i in token_indices):
            skipped_spans += 1
            continue

        # Step 8: Track partially matching token boundaries
        if any(
            offsets[i][0] < start or offsets[i][1] > end
            for i in token_indices
        ):
            partial_boundary_matches += 1

        # Step 9: Assign BIO labels
        for j, i in enumerate(token_indices):
            prefix = "B" if j == 0 else "I"
            labels[i] = f"{prefix}-{entity_type}"

        accepted_spans.append((start, end))

    # Step 10: Store aligned labels and diagnostics
    encoding["bio_labels"] = labels
    encoding["skipped_spans"] = skipped_spans
    encoding["partial_boundary_matches"] = partial_boundary_matches
    encoding["exceeds_max_length"] = len(offsets) > max_length

    return encoding
