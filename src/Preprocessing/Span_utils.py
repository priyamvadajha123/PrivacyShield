
from collections import Counter


def validate_spans(text, spans):
    """
    Validate character-level PII annotations for one document.

    Returns a dictionary containing validation statistics.
    """

    results = {
        "total_spans": len(spans),
        "exact_matches": 0,
        "string_cast_matches": 0,
        "casefold_matches": 0,
        "text_mismatches": 0,
        "invalid_positions": 0,
        "overlapping_pairs": 0
    }

    valid_spans = []

    for span in spans:
        start = span["start"]
        end = span["end"]

        if not (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(text)
        ):
            results["invalid_positions"] += 1
            continue

        extracted = text[start:end]
        target = span["text"]

        if extracted == target:
            results["exact_matches"] += 1

        elif extracted == str(target):
            results["string_cast_matches"] += 1

        elif extracted.casefold() == str(target).casefold():
            results["casefold_matches"] += 1

        else:
            results["text_mismatches"] += 1

        valid_spans.append(span)

    # Detect overlapping annotation pairs
    valid_spans.sort(key=lambda s: (s["start"], s["end"]))

    for i, a in enumerate(valid_spans):
        for b in valid_spans[i + 1:]:
            if b["start"] >= a["end"]:
                break

            if a["start"] < b["end"]:
                results["overlapping_pairs"] += 1

    return results


def validate_dataset_spans(df):
    """
    Validate all documents and aggregate annotation statistics.
    """

    totals = Counter()

    for row in df.itertuples(index=False):
        result = validate_spans(row.text, row.parsed_spans)
        totals.update(result)

    return dict(totals)
