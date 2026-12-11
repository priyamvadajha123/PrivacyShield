"""Shared PII risk assessment, span resolution, and multi-model redaction engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from src.Preprocessing.risk_mapping import RISK_GROUPS, RISK_MAPPING, get_risk_level
from src.evaluation import bio_to_spans

RISK_PRIORITY: dict[str, int] = {
    "Critical": 4,
    "High": 3,
    "Medium": 2,
    "Low": 1,
}

RISK_DISPLAY_NAMES: dict[str, str] = {
    "Critical": "Critical",
    "High": "High",
    "Medium": "Medium",
    "Low": "Context-dependent (Low)",
}

TIER_ACTIONS: dict[str, str] = {
    "Critical": "Always mask",
    "High": "Mask by default",
    "Medium": "Mask or review",
    "Low": "Review or retain (context-dependent)",
}

TIER_COLORS: dict[str, dict[str, str]] = {
    "Critical": {"bg": "#FEE2E2", "border": "#DC2626", "text": "#991B1B"},
    "High": {"bg": "#FFEDD5", "border": "#EA580C", "text": "#9A3412"},
    "Medium": {"bg": "#FEF3C7", "border": "#D97706", "text": "#92400E"},
    "Low": {"bg": "#DBEAFE", "border": "#2563EB", "text": "#1E40AF"},
}

POLICY_PRESETS: dict[str, set[str]] = {
    "balanced": {"Critical", "High"},
    "standard": {"Critical", "High", "Medium"},
    "strict": {"Critical", "High", "Medium", "Low"},
}

EXTERNAL_LABEL_ALIASES: dict[str, str] = {
    "per": "first_name",
    "person": "first_name",
    "givenname": "first_name",
    "firstname": "first_name",
    "surname": "last_name",
    "lastname": "last_name",
    "familyname": "last_name",
    "org": "company_name",
    "organization": "company_name",
    "company": "company_name",
    "loc": "city",
    "location": "city",
    "gpe": "city",
    "city": "city",
    "state": "state",
    "country": "country",
    "street": "street_address",
    "streetaddress": "street_address",
    "address": "street_address",
    "buildingnum": "street_address",
    "zipcode": "postcode",
    "postalcode": "postcode",
    "zip": "postcode",
    "postcode": "postcode",
    "telephonenum": "phone_number",
    "phone": "phone_number",
    "phonenumber": "phone_number",
    "email": "email",
    "emailaddress": "email",
    "username": "user_name",
    "password": "password",
    "pass": "password",
    "creditcardnumber": "credit_debit_card",
    "creditcard": "credit_debit_card",
    "cardnumber": "credit_debit_card",
    "accountnum": "account_number",
    "accountnumber": "account_number",
    "iban": "account_number",
    "socialnum": "ssn",
    "ssn": "ssn",
    "socialsecuritynumber": "ssn",
    "taxnum": "tax_id",
    "taxid": "tax_id",
    "idcardnum": "national_id",
    "driverlicensenum": "certificate_license_number",
    "passportnum": "national_id",
    "nationalid": "national_id",
    "dateofbirth": "date_of_birth",
    "dob": "date_of_birth",
    "date": "date",
    "time": "time",
    "ip": "ipv4",
    "ipaddress": "ipv4",
    "ipv4": "ipv4",
    "ipv6": "ipv6",
    "mac": "mac_address",
    "macaddress": "mac_address",
    "url": "url",
    "uri": "url",
    "age": "age",
    "gender": "gender",
    "apikey": "api_key",
    "secret": "api_key",
}

HF_PRESET_MODELS: list[str] = [
    "iiiorg/piiranha-v1-detect-personal-information",
    "Isotonic/distilbert_finetuned_ai4privacy_v2",
    "dslim/bert-base-NER",
]


@dataclass(frozen=True)
class ModelOption:
    """Metadata for a PII detection model backend."""

    key: str
    display_name: str
    description: str
    path: Path | None = None
    model_id: str | None = None
    available_locally: bool = True


def normalize_label(raw_label: str) -> str:
    """Map external NER/PII label names onto PrivacyShield's 55 categories where possible."""
    if raw_label in RISK_MAPPING:
        return raw_label
    compact = raw_label.lower().replace("_", "").replace("-", "").replace(" ", "")
    return EXTERNAL_LABEL_ALIASES.get(compact, raw_label.lower())


def _safe_risk_level(label: str) -> tuple[str, str]:
    """Return (normalized_label, risk_tier) without failing on unfamiliar external labels."""
    normalized = normalize_label(label)
    try:
        return normalized, get_risk_level(normalized)
    except ValueError:
        return normalized, "Medium"


def discover_available_models(project_root: Path) -> list[ModelOption]:
    """Discover trained local artifacts and supported pretrained/custom backends."""
    models: list[ModelOption] = []

    distilbert_dir = project_root / "distilbert_pii"
    if not ((distilbert_dir / "config.json").exists() and (distilbert_dir / "model.safetensors").exists()):
        alt_dir = project_root / "distilbert-pii"
        if (alt_dir / "config.json").exists() and (alt_dir / "model.safetensors").exists():
            distilbert_dir = alt_dir
    if (distilbert_dir / "config.json").exists() and (distilbert_dir / "model.safetensors").exists():
        models.append(
            ModelOption(
                key="distilbert",
                display_name="DistilBERT (Fine-tuned on Nemotron-PII)",
                description="Local fine-tuned DistilBertForTokenClassification (55 PII categories, 0.9509 held-out micro-F1).",
                path=distilbert_dir,
                available_locally=True,
            )
        )

    models.append(
        ModelOption(
            key="gliner",
            display_name="GLiNER-PII (Pretrained Benchmark)",
            description="Pretrained knowledgator/gliner-pii-base-v1.0 across all 55 PII categories.",
            model_id="knowledgator/gliner-pii-base-v1.0",
            available_locally=True,
        )
    )

    models.append(
        ModelOption(
            key="hf_custom",
            display_name="Hugging Face Token Classifier (Pretrained / Custom)",
            description="Load another Hugging Face NER/PII token-classification model (e.g., Piiranha, AI4Privacy, BERT-NER).",
            model_id=HF_PRESET_MODELS[0],
            available_locally=True,
        )
    )

    bilstm_candidates = sorted((project_root / "runs").glob("**/*.pt")) if (project_root / "runs").exists() else []
    bilstm_ckpt = bilstm_candidates[0] if bilstm_candidates else None

    models.append(
        ModelOption(
            key="bilstm_crf",
            display_name="BiLSTM-CRF (Local Checkpoint)" if bilstm_ckpt else "BiLSTM-CRF (Needs Checkpoint)",
            description="Bidirectional LSTM + linear-chain CRF sequence tagger from src/Models/bilstm_crf.py.",
            path=bilstm_ckpt or (project_root / "runs" / "bilstm-full" / "best_bilstm_crf.pt"),
            available_locally=bilstm_ckpt is not None,
        )
    )

    crf_candidates = sorted((project_root / "runs").glob("**/*.crfsuite")) if (project_root / "runs").exists() else []
    crf_path = crf_candidates[0] if crf_candidates else (project_root / "runs" / "crf-full" / "full.crfsuite")
    models.append(
        ModelOption(
            key="crf",
            display_name="CRF Baseline (Local Checkpoint)" if crf_candidates else "CRF Baseline (Needs Checkpoint)",
            description="Linear-chain CRF baseline from src/Models/crf.py using lexical and neighbor features.",
            path=crf_path,
            available_locally=bool(crf_candidates),
        )
    )

    return models


def resolve_and_annotate_spans(text: str, spans: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach risk metadata and remove overlapping spans cleanly."""
    annotated: list[dict[str, Any]] = []
    text_len = len(text)
    for idx, span in enumerate(spans):
        start = int(span["start"])
        end = int(span["end"])
        raw_label = str(span["label"])
        if not (0 <= start < end <= text_len):
            continue
        label, risk = _safe_risk_level(raw_label)
        entry: dict[str, Any] = {
            "id": idx,
            "start": start,
            "end": end,
            "label": label,
            "raw_label": raw_label,
            "risk": risk,
            "risk_display": RISK_DISPLAY_NAMES[risk],
            "action": TIER_ACTIONS[risk],
            "text": text[start:end],
        }
        if "score" in span and span["score"] is not None:
            entry["score"] = float(span["score"])
        annotated.append(entry)

    annotated.sort(key=lambda x: (-RISK_PRIORITY[x["risk"]], -(x["end"] - x["start"]), x["start"]))
    kept: list[dict[str, Any]] = []
    for item in annotated:
        if any(item["start"] < existing["end"] and item["end"] > existing["start"] for existing in kept):
            continue
        kept.append(item)

    kept.sort(key=lambda x: x["start"])
    for new_id, item in enumerate(kept):
        item["id"] = new_id
    return kept


def redact_text(
    text: str,
    spans: Sequence[dict[str, Any]],
    *,
    policy_mode: str = "standard",
    custom_tiers: Iterable[str] | None = None,
    mask_style: str = "indexed",
    entity_overrides: dict[int, bool] | None = None,
) -> dict[str, Any]:
    """Redact detected PII spans according to a 4-tier risk policy and optional per-entity overrides."""
    if custom_tiers is not None:
        redact_tiers = set(custom_tiers)
    else:
        if policy_mode not in POLICY_PRESETS:
            raise ValueError(f"Unknown policy_mode: {policy_mode}")
        redact_tiers = POLICY_PRESETS[policy_mode]

    entities = resolve_and_annotate_spans(text, spans)
    overrides = entity_overrides or {}

    label_counts: dict[str, int] = {}
    redaction_map: dict[str, str] = {}
    redacted_entities: list[dict[str, Any]] = []
    review_entities: list[dict[str, Any]] = []
    retained_entities: list[dict[str, Any]] = []
    all_entities: list[dict[str, Any]] = []

    for ent in entities:
        should_redact = overrides[ent["id"]] if ent["id"] in overrides else (ent["risk"] in redact_tiers)
        lbl = ent["label"]
        if should_redact:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
            if mask_style == "indexed":
                placeholder = f"[{lbl.upper()}_{label_counts[lbl]}]"
            elif mask_style == "blank":
                placeholder = "[REDACTED]"
            elif mask_style == "typed":
                placeholder = f"[{lbl.upper()}]"
            else:
                raise ValueError(f"Unknown mask_style: {mask_style}")
            ent_record = {**ent, "placeholder": placeholder, "redacted": True}
            redacted_entities.append(ent_record)
            redaction_map[placeholder] = ent["text"]
        else:
            ent_record = {**ent, "placeholder": ent["text"], "redacted": False}
            if ent["risk"] == "Medium":
                review_entities.append(ent_record)
            else:
                retained_entities.append(ent_record)
        all_entities.append(ent_record)

    redacted = text
    for ent_record in sorted(redacted_entities, key=lambda x: x["start"], reverse=True):
        s, e = ent_record["start"], ent_record["end"]
        redacted = redacted[:s] + ent_record["placeholder"] + redacted[e:]

    return {
        "original_text": text,
        "redacted_text": redacted,
        "policy_mode": policy_mode,
        "mask_style": mask_style,
        "entities": all_entities,
        "redacted_entities": redacted_entities,
        "review_entities": review_entities,
        "retained_entities": retained_entities,
        "redaction_map": redaction_map,
    }


def _to_bio_sequence(labels: Sequence[str]) -> list[str]:
    """Ensure token labels follow valid B-/I-/O format even for non-BIO models."""
    bio_labels: list[str] = []
    prev_type: str | None = None
    for lbl in labels:
        if lbl in {"O", "o", ""}:
            bio_labels.append("O")
            prev_type = None
            continue
        prefix, sep, ent_type = lbl.partition("-")
        if sep and prefix in {"B", "I"} and ent_type:
            bio_labels.append(f"{prefix}-{ent_type}")
            prev_type = ent_type
        else:
            tag_type = lbl.lstrip("BI-") if lbl.startswith(("B-", "I-")) else lbl
            bio_prefix = "I" if prev_type == tag_type else "B"
            bio_labels.append(f"{bio_prefix}-{tag_type}")
            prev_type = tag_type
    return bio_labels


def predict_hf_token_spans(
    text: str,
    tokenizer: Any,
    model: Any,
    *,
    device: str = "cpu",
    max_length: int = 512,
    stride: int = 128,
) -> list[dict[str, Any]]:
    """Run sliding-window Hugging Face token classification with probability averaging across windows."""
    if not text or not text.strip():
        return []

    import torch

    max_len = min(max_length, getattr(tokenizer, "model_max_length", max_length) or max_length)
    if max_len > 2048:
        max_len = max_length

    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_len,
        stride=min(stride, max(0, max_len // 2)),
        padding=False,
    )

    id2label: dict[int, str] = {int(k): v for k, v in model.config.id2label.items()}
    prob_sum: dict[tuple[int, int], Any] = {}
    prob_count: dict[tuple[int, int], int] = {}

    model.eval()
    for win_idx in range(len(enc["input_ids"])):
        input_ids = torch.tensor([enc["input_ids"][win_idx]], dtype=torch.long, device=device)
        attention_mask = torch.tensor([enc["attention_mask"][win_idx]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu()

        seq_ids = enc.sequence_ids(win_idx)
        offsets = enc["offset_mapping"][win_idx]
        for tok_idx, (seq_id, (start, end)) in enumerate(zip(seq_ids, offsets)):
            if seq_id != 0 or start == end:
                continue
            span_key = (int(start), int(end))
            tok_probs = probs[tok_idx]
            if span_key in prob_sum:
                prob_sum[span_key] = prob_sum[span_key] + tok_probs
                prob_count[span_key] += 1
            else:
                prob_sum[span_key] = tok_probs.clone()
                prob_count[span_key] = 1

    ordered_keys = sorted(prob_sum)
    if not ordered_keys:
        return []

    ordered_labels_raw: list[str] = []
    span_scores: dict[tuple[int, int], float] = {}
    for k in ordered_keys:
        avg_probs = prob_sum[k] / prob_count[k]
        best_id = int(avg_probs.argmax().item())
        ordered_labels_raw.append(id2label[best_id])
        span_scores[k] = float(avg_probs[best_id].item())

    ordered_labels = _to_bio_sequence(ordered_labels_raw)
    spans = bio_to_spans(ordered_keys, ordered_labels, repair=True)

    for sp in spans:
        tok_scores = [span_scores[k] for k in ordered_keys if k[0] >= sp["start"] and k[1] <= sp["end"]]
        if tok_scores:
            sp["score"] = round(sum(tok_scores) / len(tok_scores), 4)
    return spans


# Backwards-compatible alias
predict_distilbert_spans = predict_hf_token_spans


def predict_gliner_spans(
    text: str,
    model: Any,
    *,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Run chunked GLiNER-PII prediction and map entities back to the 55 PII categories."""
    if not text or not text.strip():
        return []

    from src.Models.gliner_baseline import GLINER_LABELS, LABEL_TO_CATEGORY, split_document

    labels = list(GLINER_LABELS.values())
    best_by_key: dict[tuple[int, int, str], float] = {}

    for offset, chunk in split_document(text):
        entities = model.predict_entities(chunk, labels, threshold=threshold)
        for entity in entities:
            category = LABEL_TO_CATEGORY.get(entity["label"], normalize_label(entity["label"]))
            key = (offset + int(entity["start"]), offset + int(entity["end"]), category)
            score = round(float(entity.get("score", threshold)), 4)
            if key not in best_by_key or score > best_by_key[key]:
                best_by_key[key] = score

    return [
        {"start": s, "end": e, "label": label, "score": score}
        for (s, e, label), score in sorted(best_by_key.items())
    ]


def get_policy_summary_rows() -> list[dict[str, Any]]:
    """Return a structured summary of the 4-tier risk policy across all 55 PII categories."""
    return [
        {
            "Tier": RISK_DISPLAY_NAMES[tier],
            "Default Action": TIER_ACTIONS[tier],
            "Category Count": len(categories),
            "Categories": ", ".join(categories),
        }
        for tier, categories in RISK_GROUPS.items()
    ]


def build_predictor(
    model_option: ModelOption,
    *,
    gliner_threshold: float = 0.5,
    hf_model_id: str | None = None,
    crf_feature_set: str = "full",
    custom_path: str | None = None,
) -> Callable[[str], list[dict[str, Any]]]:
    """Load the selected model backend and return a `predict_spans(text)` callable."""
    if model_option.key == "distilbert":
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if model_option.path is None:
            raise ValueError("DistilBERT path is missing")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(str(model_option.path), local_files_only=True)
        model = AutoModelForTokenClassification.from_pretrained(str(model_option.path), local_files_only=True)
        model.to(device)
        model.eval()
        return lambda text: predict_hf_token_spans(text, tokenizer, model, device=device)

    if model_option.key == "gliner":
        from src.Models.gliner_baseline import load_gliner

        target_id = hf_model_id or model_option.model_id or "knowledgator/gliner-pii-base-v1.0"
        model = load_gliner(target_id)
        return lambda text: predict_gliner_spans(text, model, threshold=gliner_threshold)

    if model_option.key == "hf_custom":
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        target_id = (hf_model_id or model_option.model_id or "").strip()
        if not target_id:
            raise ValueError("Please specify a Hugging Face model ID or local folder path.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(target_id, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(target_id)
        model.to(device)
        model.eval()
        return lambda text: predict_hf_token_spans(text, tokenizer, model, device=device)

    if model_option.key == "bilstm_crf":
        from src.Models.bilstm_crf import BiLSTMCRFPredictor

        ckpt_path = Path(custom_path) if custom_path else model_option.path
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError(f"BiLSTM-CRF checkpoint not found at: {ckpt_path}")
        if ckpt_path.is_dir():
            for name in ("bilstm_crf.pt", "best_bilstm_crf.pt"):
                if (ckpt_path / name).exists():
                    ckpt_path = ckpt_path / name
                    break
            else:
                pts = sorted(ckpt_path.glob("*.pt"))
                if not pts:
                    raise FileNotFoundError(f"No .pt checkpoint found in {ckpt_path}")
                ckpt_path = pts[0]
        predictor = BiLSTMCRFPredictor(ckpt_path)
        return predictor.predict_spans

    if model_option.key == "crf":
        from src.Models.crf import CRFPredictor

        ckpt_path = Path(custom_path) if custom_path else model_option.path
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError(f"CRF model file not found at: {ckpt_path}")
        predictor = CRFPredictor(ckpt_path, feature_set=crf_feature_set)
        return predictor.predict_spans

    raise ValueError(f"Unsupported model option: {model_option.key}")
