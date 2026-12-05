import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.Models.crf import CRFPredictor, optimizer_parameters
from src.Models.crf_experiment import alignment_report, develop, development_split, evaluate_held_out
from src.Models.crf_features import FEATURE_SETS, document_features
from src.Preprocessing.word_preprocessing import align_word_bio, align_word_bio_with_offsets
from src.evaluation import bio_to_spans, evaluate_spans


def span(start, end, label):
    return {"start": start, "end": end, "label": label}


def synthetic_rows(first, count):
    records = []
    for i in range(first, first + count):
        name = "Sample" + str(i)
        code = str(100000 + i)
        for variant in ("Contact", "Applicant"):
            text = f"{variant}: {name}. Ref: {code}. The review is pending."
            annotations = [
                dict(span(text.index(value), text.index(value) + len(value), label), text=value)
                for value, label in ((name, "person"), (code, "reference"))
            ]
            records.append({"uid": i, "text": text, "spans": repr(annotations)})
    return pd.DataFrame(records)


def contextual_rows(first, count):
    """Only a neighboring cue distinguishes the two types for a given value."""
    rows = []
    for group in range(first, first + count):
        for cue, label in (("owner", "person"), ("asset", "reference")):
            value = f"Sample{group:04d}"
            text = f"Field {cue} {value} recorded."
            start = text.index(value)
            annotation = {"start": start, "end": start + len(value),
                          "label": label, "text": value}
            rows.append({"uid": group, "text": text, "spans": repr([annotation])})
    return pd.DataFrame(rows)


class AlignmentTests(unittest.TestCase):
    def test_distinct_outcomes_and_shared_api(self):
        text = "Alpha  B_2!"
        gold = [span(-1, 1, "bad"), span(1, 3, "partial"), span(3, 5, "collision"),
                span(5, 7, "space"), span(7, 10, "exact"), span(8, 9, "nested")]
        tokens, offsets, tags, outcomes = align_word_bio_with_offsets(text, gold)
        self.assertEqual(tokens, ["Alpha", "B", "_", "2", "!"])
        self.assertEqual([status for _, status in outcomes],
                         ["invalid_offsets", "partial_boundary", "token_conflict",
                          "no_intersecting_token", "exact", "overlapping_annotation"])
        self.assertEqual(align_word_bio(text, gold), (tokens, tags, 4))
        self.assertEqual(bio_to_spans(offsets, tags, repair=False),
                         [span(0, 5, "partial"), span(7, 10, "exact")])

    def test_round_trip_detects_whitespace_trim(self):
        frame = pd.DataFrame([{"text": " Émilie", "parsed_spans": [
            dict(span(0, 7, "person"), text=" Émilie")]}])
        report = alignment_report(frame)
        self.assertEqual(report["outcomes"], {"partial_boundary": 1})
        self.assertEqual(report["gold_bio_round_trip"]["micro"]["fn"], 1)

    def test_i_tag_repair_and_strict_validation(self):
        offsets = [(0, 1), (3, 4), (5, 6), (6, 7)]
        tags = ["I-name", "I-name", "I-other", "B-other"]
        self.assertEqual(bio_to_spans(offsets, tags),
                         [span(0, 4, "name"), span(5, 6, "other"), span(6, 7, "other")])
        with self.assertRaises(ValueError):
            bio_to_spans(offsets, tags, repair=False)
        with self.assertRaises(ValueError):
            bio_to_spans(offsets, tags[:1])

    def test_entity_metrics_are_exact_typed_and_document_local(self):
        name = span(0, 2, "name")
        reference = span(5, 6, "reference")
        predicted = [[name, span(5, 7, "reference"), span(8, 9, "extra")], [name]]
        results = evaluate_spans([[name, name, reference], []], predicted)
        self.assertEqual(results["micro"]["tp"], 1)
        self.assertEqual(results["micro"]["fp"], 3)
        self.assertEqual(results["micro"]["fn"], 2)
        self.assertAlmostEqual(results["macro_f1"], 0.25)
        self.assertEqual(results["per_class"]["extra"]["support"], 0)
        with self.assertRaises(ValueError):
            evaluate_spans([[]], [])


class ExperimentTests(unittest.TestCase):
    def test_optimizer_parameters_and_feature_scaling(self):
        self.assertEqual(optimizer_parameters("lbfgs", c1=0)["c1"], 0)
        params = optimizer_parameters("l2sgd", eta=0.005, c2=1)
        self.assertNotIn("c1", params)
        self.assertEqual(params["calibration.eta"], 0.005)
        self.assertEqual(params["calibration.max_trials"], 1)
        with self.assertRaises(ValueError):
            optimizer_parameters("l2sgd", c1=0)
        with self.assertRaises(ValueError):
            optimizer_parameters("lbfgs", eta=0.005)
        self.assertEqual(document_features(["a" * 100])[0]["length"], 1.0)

    def test_sgd_reports_applied_parameters_and_reproduces_scores(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            synthetic_rows(0, 20).to_parquet(data / "train.parquet")
            kwargs = dict(optimizer="l2sgd", eta=0.005, max_iterations=3)
            a = develop(data, data / "a", ["full"], **kwargs)["trials"]["full"]
            b = develop(data, data / "b", ["full"], **kwargs)["trials"]["full"]
            self.assertNotIn("c1", a["training"]["parameters"])
            self.assertEqual(a["training"]["parameters"]["calibration.eta"], 0.005)
            self.assertEqual(a["validation"], b["validation"])

    def test_features_disable_lexical_identity_and_context(self):
        full = document_features(["Alpha", "42"], "full")[0]
        no_context = document_features(["Alpha", "42"], "no_context")[0]
        no_lexical = document_features(["Alpha", "42"], "no_lexical")[0]
        shape_only = document_features(["Alpha", "42"], "shape_only")[0]
        self.assertIn("+1:word", full)
        self.assertIn("word", no_context)
        self.assertNotIn("+1:digit", no_context)
        self.assertIn("+1:digit", no_lexical)
        self.assertNotIn("+1:word", no_lexical)
        self.assertNotIn("word", shape_only)
        self.assertNotIn("+1:digit", shape_only)

    def test_split_keeps_uids_and_excludes_validation_text_from_training(self):
        source = synthetic_rows(0, 20)
        train, validation, _ = development_split(source)
        self.assertTrue(set(train.uid).isdisjoint(validation.uid))
        source.loc[source.uid == train.uid.iloc[0], "text"] = validation.text.iloc[0]
        train, same_validation, removed = development_split(source)
        self.assertEqual(removed, 2)
        self.assertTrue(set(train.text).isdisjoint(same_validation.text))
        self.assertEqual(validation.uid.tolist(), same_validation.uid.tolist())

    def test_lexical_context_disambiguates_identical_value_shapes(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            contextual_rows(0, 50).to_parquet(data / "train.parquet")
            report = develop(data, data / "run", FEATURE_SETS)
            self.assertEqual(report["selected_feature_set"], "full")
            for name, trial in report["trials"].items():
                score = trial["validation"]["micro"]["f1"]
                self.assertEqual(score, 1.0 if name == "full" else 0.5)

    def test_train_ablations_reload_and_score_disjoint_test(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            run = data / "run"
            synthetic_rows(0, 20).to_parquet(data / "train.parquet")
            # Development works before the test file exists.
            report = develop(data, run, FEATURE_SETS, max_iterations=20)
            self.assertEqual(set(report["trials"]), set(FEATURE_SETS))
            self.assertEqual(report, json.loads((run / "validation.json").read_text()))
            selected = report["selected_feature_set"]
            predictor = CRFPredictor(run / f"{selected}.crfsuite", selected)
            self.assertEqual(predictor.predict_spans(" "), [])
            synthetic_rows(0, 3).to_parquet(data / "test.parquet")
            with self.assertRaisesRegex(ValueError, "Held-out leakage"):
                evaluate_held_out(data, run)
            synthetic_rows(50, 3).to_parquet(data / "test.parquet")
            test = evaluate_held_out(data, run, score_workers=2)
            self.assertEqual(test["scores"]["micro"]["support"], 12)
            self.assertGreater(test["scores"]["micro"]["f1"], 0.9)
            self.assertEqual(test["feature_set"], selected)
            with self.assertRaises(FileExistsError):
                evaluate_held_out(data, run)
