"""Exact entity scoring shared by models that emit character spans."""

from collections import Counter


def bio_to_spans(offsets, labels, *, repair=True):
    """Decode BIO tags into half-open character spans.

    An orphan I tag starts a new entity in prediction mode. Use repair=False
    to validate gold BIO sequences. Filter masked/subword special tokens first.
    """
    spans = []
    active = None
    for (start, end), label in zip(offsets, labels, strict=True):
        if label == "O":
            active = None
            continue
        prefix, _, entity_type = label.partition("-")
        if prefix not in {"B", "I"} or not entity_type:
            raise ValueError("Invalid BIO label")
        if prefix == "I" and active is not None and active["label"] == entity_type:
            active["end"] = end
        else:
            if prefix == "I" and not repair:
                raise ValueError("Invalid BIO continuation")
            active = {"start": start, "end": end, "label": entity_type}
            spans.append(active)
    return spans


def _scores(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "support": tp + fn,
        "tp": tp, "fp": fp, "fn": fn,
    }


def evaluate_spans(gold_documents, predicted_documents):
    """Score paired documents in identical order using (start, end, label).

    Count duplicate spans with multiplicity. Report macro F1 over types with
    gold support and include prediction-only types in micro and per-class scores.
    """
    tp, fp, fn = Counter(), Counter(), Counter()
    for gold, predicted in zip(gold_documents, predicted_documents, strict=True):
        expected = Counter((s["start"], s["end"], s["label"]) for s in gold)
        actual = Counter((s["start"], s["end"], s["label"]) for s in predicted)
        for counts, difference in ((tp, expected & actual),
                                   (fp, actual - expected),
                                   (fn, expected - actual)):
            for (_, _, label), count in difference.items():
                counts[label] += count

    per_class = {label: _scores(tp[label], fp[label], fn[label])
                 for label in sorted(tp.keys() | fp.keys() | fn.keys())}
    supported = [m["f1"] for m in per_class.values() if m["support"]]
    return {
        "micro": _scores(tp.total(), fp.total(), fn.total()),
        "macro_f1": sum(supported) / len(supported) if supported else 0.0,
        "per_class": per_class,
    }
