import unittest
from pathlib import Path

from src.redaction import (
    _to_bio_sequence,
    discover_available_models,
    get_policy_summary_rows,
    normalize_label,
    predict_gliner_spans,
    redact_text,
    resolve_and_annotate_spans,
)


class _StubGLiNER:
    def predict_entities(self, text, labels, threshold=0.5):
        idx = text.find("John")
        if idx == -1:
            return []
        return [{"start": idx, "end": idx + 4, "label": "first name", "score": 0.92}]


class TestRedactionEngine(unittest.TestCase):
    def test_overlap_resolution_prefers_higher_risk_then_length(self):
        text = "API key sk_live_12345 in Boston"
        spans = [
            {"start": 8, "end": 21, "label": "api_key"},
            {"start": 8, "end": 15, "label": "company_name"},
            {"start": 25, "end": 31, "label": "city"},
        ]
        resolved = resolve_and_annotate_spans(text, spans)
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0]["label"], "api_key")
        self.assertEqual(resolved[0]["risk"], "Critical")
        self.assertEqual(resolved[1]["label"], "city")
        self.assertEqual(resolved[1]["risk"], "Low")

    def test_policy_presets_and_mask_styles(self):
        text = "John (SSN 123-45-6789) works in Boston."
        spans = [
            {"start": 0, "end": 4, "label": "first_name"},
            {"start": 10, "end": 21, "label": "ssn"},
            {"start": 32, "end": 38, "label": "city"},
        ]

        balanced = redact_text(text, spans, policy_mode="balanced", mask_style="indexed")
        self.assertEqual(balanced["redacted_text"], "John (SSN [SSN_1]) works in Boston.")
        self.assertEqual(len(balanced["review_entities"]), 1)
        self.assertEqual(len(balanced["retained_entities"]), 1)

        standard = redact_text(text, spans, policy_mode="standard", mask_style="typed")
        self.assertEqual(standard["redacted_text"], "[FIRST_NAME] (SSN [SSN]) works in Boston.")

        strict = redact_text(text, spans, policy_mode="strict", mask_style="blank")
        self.assertEqual(strict["redacted_text"], "[REDACTED] (SSN [REDACTED]) works in [REDACTED].")

    def test_entity_overrides(self):
        text = "Email john@acme.org in Boston"
        spans = [
            {"start": 6, "end": 19, "label": "email"},
            {"start": 23, "end": 29, "label": "city"},
        ]
        res = redact_text(
            text,
            spans,
            policy_mode="standard",
            mask_style="indexed",
            entity_overrides={0: False, 1: True},
        )
        self.assertEqual(res["redacted_text"], "Email john@acme.org in [CITY_1]")
        self.assertEqual(res["redaction_map"], {"[CITY_1]": "Boston"})

    def test_external_label_normalization_and_bio_conversion(self):
        self.assertEqual(normalize_label("GIVENNAME"), "first_name")
        self.assertEqual(normalize_label("SOCIALNUM"), "ssn")
        self.assertEqual(normalize_label("ORG"), "company_name")
        self.assertEqual(
            _to_bio_sequence(["O", "EMAIL", "EMAIL", "PER"]),
            ["O", "B-EMAIL", "I-EMAIL", "B-PER"],
        )

    def test_gliner_span_prediction_helper(self):
        spans = predict_gliner_spans("Hello John!", _StubGLiNER(), threshold=0.5)
        self.assertEqual(spans, [{"start": 6, "end": 10, "label": "first_name", "score": 0.92}])

    def test_discover_models_and_policy_summary(self):
        root = Path(__file__).resolve().parent.parent
        models = discover_available_models(root)
        keys = {m.key for m in models}
        self.assertTrue({"distilbert", "gliner", "hf_custom", "bilstm_crf", "crf"}.issubset(keys))
        summary = get_policy_summary_rows()
        self.assertEqual(sum(r["Category Count"] for r in summary), 55)


if __name__ == "__main__":
    unittest.main()
