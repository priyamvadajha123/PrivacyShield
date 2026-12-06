"""Word-level CRF observation features computed from raw text tokens."""

FEATURE_SETS = ("full", "no_context", "no_lexical", "shape_only")


def document_features(tokens, feature_set="full"):
    """Group features for controlled lexical and context ablations."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    lexical = feature_set in {"full", "no_context"}
    context = feature_set in {"full", "no_lexical"}
    features = []
    for i, token in enumerate(tokens):
        word = token.lower()
        # Bound length and shape to control capacity on very long identifiers.
        attributes = {
            "bias": 1.0,
            "upper": token.isupper(),
            "title": token.istitle(),
            "digit": token.isdigit(),
            "length": min(len(token), 30) / 30.0,
            "shape": "".join("X" if c.isupper() else "x" if c.islower()
                             else "d" if c.isdigit() else "p" for c in token[:12]),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        }
        if lexical:
            attributes.update({"word": word, "prefix2": word[:2], "suffix3": word[-3:]})
        if context:
            for delta in (-1, 1):
                j = i + delta
                if 0 <= j < len(tokens):
                    neighbor = tokens[j]
                    attributes[f"{delta:+d}:title"] = neighbor.istitle()
                    attributes[f"{delta:+d}:digit"] = neighbor.isdigit()
                    if lexical:
                        attributes[f"{delta:+d}:word"] = neighbor.lower()
        features.append(attributes)
    return features
