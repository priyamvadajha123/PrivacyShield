
"""
BIO label mapping utilities for PrivacyShield.
"""


def build_label_mapping(train_df, spans_column="parsed_spans"):
    """
    Build BIO label mappings from the training annotations.

    Returns:
        label2id: Dictionary mapping BIO labels to integer IDs.
        id2label: Dictionary mapping integer IDs to BIO labels.
    """

    entity_types = set()

    for spans in train_df[spans_column]:
        for span in spans:
            entity_types.add(span["label"])

    label2id = {"O": 0}

    for entity_type in sorted(entity_types):
        label2id[f"B-{entity_type}"] = len(label2id)
        label2id[f"I-{entity_type}"] = len(label2id)

    id2label = {
        idx: label
        for label, idx in label2id.items()
    }

    return label2id, id2label


def encode_bio_labels(labels, label2id):
    """
    Convert a sequence of BIO labels into integer IDs.
    """

    return [label2id[label] for label in labels]


def decode_bio_labels(label_ids, id2label):
    """
    Convert integer IDs back into BIO label strings.
    """

    return [id2label[idx] for idx in label_ids]
