"""Training and inference using the native CRFsuite model format."""

from collections import Counter
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import pycrfsuite

from src.Models.crf_features import document_features
from src.Preprocessing.word_preprocessing import align_word_bio_with_offsets, tokenize_with_offsets
from src.evaluation import bio_to_spans


def optimizer_parameters(optimizer, *, c1=None, c2=0.1, max_iterations=50,
                         eta=None, min_feature_frequency=0.0):
    """Return the exact native parameters for the chosen optimizer."""
    if optimizer not in {"lbfgs", "l2sgd"}:
        raise ValueError("Expected lbfgs or l2sgd")
    if (max_iterations < 1 or not isfinite(c2) or c2 < 0
            or not isfinite(min_feature_frequency) or min_feature_frequency < 0):
        raise ValueError("Invalid optimizer parameters")
    params = {
        "c2": c2, "max_iterations": max_iterations,
        "feature.possible_transitions": True,
        "feature.minfreq": min_feature_frequency,
    }
    if optimizer == "lbfgs":
        if eta is not None or (c1 is not None and (not isfinite(c1) or c1 < 0)):
            raise ValueError("L-BFGS accepts nonnegative c1 and no SGD rate")
        params["c1"] = 0.1 if c1 is None else c1
    else:
        if c1 is not None or c2 <= 0:
            raise ValueError("L2-SGD requires positive c2 and does not accept c1")
        if eta is not None:
            if not isfinite(eta) or eta <= 0:
                raise ValueError("SGD rate must be positive and finite")
            params.update({"calibration.eta": eta, "calibration.max_trials": 1})
    return params


def train_crf(frame, model_path, *, feature_set="full", optimizer="lbfgs", c1=None,
              c2=0.1, max_iterations=50, eta=None, min_feature_frequency=0.0,
              verbose=False):
    """Fit a document-level linear-chain CRF from the training partition."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    params = optimizer_parameters(
        optimizer, c1=c1, c2=c2, max_iterations=max_iterations, eta=eta,
        min_feature_frequency=min_feature_frequency,
    )
    trainer = pycrfsuite.Trainer(algorithm=optimizer, verbose=verbose)
    trainer.set_params(params)
    effective_params = {name: trainer.get(name) for name in trainer.params()}

    count = 0
    observed = Counter()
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
            "iterations": len(log.iterations), "optimizer": optimizer,
            "parameters": effective_params, "training_bio_counts": dict(observed),
            "generated_features": log.featgen_num_features,
            "loss_history": [event.get("loss") for event in log.iterations],
            "model_bytes": model_path.stat().st_size}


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
