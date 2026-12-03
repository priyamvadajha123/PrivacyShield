"""Training and inference using the native CRFsuite model format."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pycrfsuite

from src.Models.crf_features import document_features
from src.Preprocessing.word_preprocessing import align_word_bio_with_offsets, tokenize_with_offsets
from src.evaluation import bio_to_spans


def train_crf(frame, model_path, *, feature_set="full", c1=0.1, c2=0.1, max_iterations=50):
    """Fit a document-level linear-chain CRF from the training partition."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    trainer = pycrfsuite.Trainer(algorithm="lbfgs", verbose=False)
    trainer.set_params({
        "c1": c1, "c2": c2, "max_iterations": max_iterations,
        "feature.possible_transitions": True,
    })

    count = 0
    observed = set()
    for row in frame.itertuples(index=False):
        tokens, _, labels, _ = align_word_bio_with_offsets(row.text, row.parsed_spans)
        if tokens:
            trainer.append(document_features(tokens, feature_set), labels)
            observed.update(labels)
            count += 1
    if len(observed) < 2:
        raise ValueError("CRF training requires at least two observed BIO labels")

    with TemporaryDirectory(dir=model_path.parent) as directory:
        temporary_model = Path(directory) / model_path.name
        trainer.train(str(temporary_model))
        temporary_model.replace(model_path)
    log = trainer.logparser
    return {"training_documents": count, "observed_bio_labels": sorted(observed),
            "iterations": len(log.iterations)}


class CRFPredictor:
    """Load a trained model and reproduce its training-time feature set."""

    def __init__(self, model_path, feature_set):
        self.feature_set = feature_set
        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(str(model_path))

    def predict_spans(self, text):
        """Predict labeled half-open character spans for one raw document."""
        tokens, offsets = tokenize_with_offsets(text)
        if not tokens:
            return []
        labels = self.tagger.tag(document_features(tokens, self.feature_set))
        return bio_to_spans(offsets, labels)
