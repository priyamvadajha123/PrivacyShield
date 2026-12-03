"""Run CRF development and held-out evaluation as separate commands."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import monotonic

from src.Models.crf import CRFPredictor, train_crf
from src.Models.crf_features import FEATURE_SETS
from src.Preprocessing.Splitting import split_train_validation
from src.Preprocessing.Span_utils import validate_dataset_spans
from src.Preprocessing.data_loader import load_partition
from src.Preprocessing.label_mapping import build_label_mapping
from src.Preprocessing.word_preprocessing import align_word_bio_with_offsets
from src.evaluation import bio_to_spans, evaluate_spans

SPLIT_SEED = 42
VALIDATION_FRACTION = 0.20
DEPENDENCIES = ("pandas", "numpy", "pyarrow", "scikit-learn", "python-crfsuite")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _groups(frame):
    if frame["uid"].isna().any():
        raise ValueError("Missing UID in experiment data")
    return set(frame["uid"])


def development_split(source):
    """Keep the team split and exclude exact validation-text copies from fit."""
    _groups(source)
    train, validation = split_train_validation(
        source, test_size=VALIDATION_FRACTION, random_state=SPLIT_SEED
    )
    repeated = train["text"].isin(set(validation["text"]))
    return train.loc[~repeated], validation, int(repeated.sum())


def alignment_report(frame):
    """Count alignment outcomes by class and round-trip against original gold."""
    counts = Counter()
    by_label = defaultdict(Counter)
    failed_documents = 0

    def reconstructed():
        nonlocal failed_documents
        for row in frame.itertuples(index=False):
            _, offsets, labels, outcomes = align_word_bio_with_offsets(row.text, row.parsed_spans)
            for label, status in outcomes:
                counts[status] += 1
                by_label[label][status] += 1
            failed_documents += any(status != "exact" for _, status in outcomes)
            yield bio_to_spans(offsets, labels, repair=False)

    round_trip = evaluate_spans(frame["parsed_spans"], reconstructed())
    return {
        "documents": len(frame),
        "documents_with_alignment_failures": failed_documents,
        "outcomes": dict(counts),
        "outcomes_by_class": {label: dict(c) for label, c in by_label.items()},
        "annotation_integrity": validate_dataset_spans(frame),
        "gold_bio_round_trip": round_trip,
    }


def _score(frame, predictor):
    return evaluate_spans(frame["parsed_spans"],
                          (predictor.predict_spans(t) for t in frame["text"]))


def develop(data_dir, run_dir, feature_sets, *, max_iterations=50, c1=0.1, c2=0.1,
            max_train_groups=None, score_train=False):
    """Compare feature sets on a fixed validation set and freeze the winner."""
    feature_sets = tuple(feature_sets)
    if not feature_sets or any(name not in FEATURE_SETS for name in feature_sets):
        raise ValueError("Expected recognized feature sets")
    if len(set(feature_sets)) != len(feature_sets):
        raise ValueError("Feature sets must be unique")
    if max_train_groups is not None and max_train_groups < 1:
        raise ValueError("Training group limit must be positive")

    source = load_partition(data_dir, "train")
    train, validation, duplicates = development_split(source)
    if max_train_groups is not None:
        uids = train["uid"].drop_duplicates()
        keep = uids.sample(n=min(len(uids), max_train_groups), random_state=SPLIT_SEED)
        train = train.loc[train["uid"].isin(keep)]
    label2id, _ = build_label_mapping(train)

    # Use a fresh directory so multiple runs cannot overwrite a frozen selection.
    run_dir.mkdir(parents=True, exist_ok=False)
    configuration = {"max_iterations": max_iterations, "c1": c1, "c2": c2}
    report = {
        "split": {"seed": SPLIT_SEED, "validation_fraction": VALIDATION_FRACTION,
                  "excluded_train_duplicate_text_rows": duplicates,
                  "max_train_groups": max_train_groups},
        "environment": {"python": platform.python_version(),
                        **{name: version(name) for name in DEPENDENCIES}},
        "train_source_sha256": _digest(data_dir / "train.parquet"),
        "training_label2id": label2id,
        "configuration": configuration,
        "training_alignment": alignment_report(train),
        "validation_alignment": alignment_report(validation),
        "trials": {},
    }

    for feature_set in feature_sets:
        model_path = run_dir / f"{feature_set}.crfsuite"
        start = monotonic()
        training = train_crf(train, model_path, feature_set=feature_set, **configuration)
        training["seconds"] = monotonic() - start
        predictor = CRFPredictor(model_path, feature_set)
        trial = {"training": training, "validation": _score(validation, predictor),
                 "model_sha256": _digest(model_path)}
        if score_train:
            trial["training_scores"] = _score(train, predictor)
        report["trials"][feature_set] = trial

    # Use trial order as a deterministic tie-break, with full first by default.
    best = max(feature_sets, key=lambda name: report["trials"][name]["validation"]["micro"]["f1"])
    report["selected_feature_set"] = best
    _write_json(run_dir / "validation.json", report)
    return report


def evaluate_held_out(data_dir, run_dir):
    """Score only the frozen validation winner on the original test partition."""
    with (run_dir / "validation.json").open() as stream:
        development = json.load(stream)
    if development["split"]["max_train_groups"] is not None:
        raise ValueError("Use an unrestricted development run for final evaluation")
    destination = run_dir / "test.json"
    if destination.exists():
        raise FileExistsError("Held-out report already exists for this run")

    feature_set = development["selected_feature_set"]
    if feature_set not in FEATURE_SETS:
        raise ValueError("Unknown selected feature set")
    model_path = run_dir / f"{feature_set}.crfsuite"
    trial = development["trials"][feature_set]
    if _digest(model_path) != trial["model_sha256"]:
        raise ValueError("Selected model changed since development")
    if _digest(data_dir / "train.parquet") != development["train_source_sha256"]:
        raise ValueError("Training source changed since development")

    source = load_partition(data_dir, "train")
    test = load_partition(data_dir, "test")
    shared_uids = _groups(source) & _groups(test)
    shared_text = set(source["text"]) & set(test["text"])
    if shared_uids or shared_text:
        raise ValueError(f"Held-out leakage: {len(shared_uids)} shared UIDs, "
                         f"{len(shared_text)} shared exact texts")

    report = {
        "feature_set": feature_set,
        "model_sha256": trial["model_sha256"],
        "test_source_sha256": _digest(data_dir / "test.parquet"),
        "alignment": alignment_report(test),
        "scores": _score(test, CRFPredictor(model_path, feature_set)),
    }
    _write_json(destination, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    dev = stages.add_parser("develop")
    final = stages.add_parser("test")
    for stage in (dev, final):
        stage.add_argument("--data-dir", required=True, type=Path)
        stage.add_argument("--run-dir", required=True, type=Path)
    dev.add_argument("--features", nargs="+", choices=FEATURE_SETS, default=FEATURE_SETS)
    dev.add_argument("--c1", type=float, default=0.1)
    dev.add_argument("--c2", type=float, default=0.1)
    dev.add_argument("--max-iterations", type=int, default=50)
    dev.add_argument("--max-train-groups", type=int)
    dev.add_argument("--score-train", action="store_true")
    args = parser.parse_args()

    if args.stage == "develop":
        report = develop(args.data_dir, args.run_dir, args.features, c1=args.c1, c2=args.c2,
                         max_iterations=args.max_iterations, max_train_groups=args.max_train_groups,
                         score_train=args.score_train)
        selected = report["selected_feature_set"]
        print(f"Selected {selected} on validation")
        print(report["trials"][selected]["validation"]["micro"])
    else:
        report = evaluate_held_out(args.data_dir, args.run_dir)
        print(f"Held-out scores for {report['feature_set']}")
        print(report["scores"]["micro"])


if __name__ == "__main__":
    main()
