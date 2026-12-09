
"""Pretrained GLiNER-PII baseline for PrivacyShield."""

from pathlib import Path
from gliner import GLiNER

MODEL_ID = "knowledgator/gliner-pii-base-v1.0"


GLINER_LABELS = {
    "account_number": "bank account number",
    "age": "age",
    "api_key": "API key",
    "bank_routing_number": "bank routing number",
    "biometric_identifier": "biometric identifier",
    "blood_type": "blood type",
    "certificate_license_number": "certificate or license number",
    "city": "city",
    "company_name": "company name",
    "coordinate": "geographic coordinates",
    "country": "country",
    "county": "county",
    "credit_debit_card": "credit or debit card number",
    "customer_id": "customer identifier",
    "cvv": "card verification code",
    "date": "date",
    "date_of_birth": "date of birth",
    "date_time": "date and time",
    "device_identifier": "device identifier",
    "education_level": "education level",
    "email": "email address",
    "employee_id": "employee identifier",
    "employment_status": "employment status",
    "fax_number": "fax number",
    "first_name": "first name",
    "gender": "gender",
    "health_plan_beneficiary_number": "health insurance beneficiary number",
    "http_cookie": "HTTP cookie",
    "ipv4": "IPv4 address",
    "ipv6": "IPv6 address",
    "language": "language",
    "last_name": "last name",
    "license_plate": "vehicle license plate",
    "mac_address": "MAC address",
    "medical_record_number": "medical record number",
    "national_id": "national identification number",
    "occupation": "occupation",
    "password": "password",
    "phone_number": "phone number",
    "pin": "personal identification number PIN",
    "political_view": "political opinion",
    "postcode": "postal code",
    "race_ethnicity": "race or ethnicity",
    "religious_belief": "religious belief",
    "sexuality": "sexual orientation",
    "ssn": "social security number",
    "state": "state or province",
    "street_address": "street address",
    "swift_bic": "SWIFT BIC code",
    "tax_id": "tax identification number",
    "time": "time",
    "unique_id": "unique identifier",
    "url": "URL",
    "user_name": "username",
    "vehicle_identifier": "vehicle identification number"
}

LABEL_TO_CATEGORY = {
    description: category
    for category, description in GLINER_LABELS.items()
}


import hashlib
import json
import pickle
import re
from pathlib import Path


def split_document(text, max_chars=700, overlap_chars=150):
    """Split long documents at word boundaries with overlap."""
    if max_chars <= 0 or not 0 <= overlap_chars < max_chars:
        raise ValueError("Invalid chunk settings")

    words = list(re.finditer(r"\S+", text))
    chunks = []
    i = 0

    while i < len(words):
        start = words[i].start()
        j = i

        while j < len(words):
            if j > i and words[j].end() - start > max_chars:
                break
            j += 1

        end = words[j - 1].end()
        chunks.append((start, text[start:end]))

        if j == len(words):
            break

        k = j - 1
        while k > i and words[k].start() > end - overlap_chars:
            k -= 1

        i = max(i + 1, k)

    return chunks


def predict_document(model, text, threshold=0.5):
    """Predict PII with original document character offsets."""
    labels = list(GLINER_LABELS.values())
    found = set()

    for offset, chunk in split_document(text):
        entities = model.predict_entities(
            chunk,
            labels,
            threshold=threshold
        )

        for entity in entities:
            found.add((
                offset + entity["start"],
                offset + entity["end"],
                LABEL_TO_CATEGORY[entity["label"]]
            ))

    return [
        {"start": s, "end": e, "label": label}
        for s, e, label in sorted(found)
    ]


def save_pickle_atomic(data, path):
    """Save a checkpoint without overwriting it halfway."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    temporary.replace(path)


def run_resumable_evaluation(
    model,
    texts,
    output_dir,
    batch_size=100,
    threshold=0.5
):
    """Save completed batches and resume interrupted inference."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    texts = list(texts)

    # Fingerprint the text sequence and evaluation configuration.
    hasher = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)

    config = {
        "model": MODEL_ID,
        "data_hash": hasher.hexdigest(),
        "documents": len(texts),
        "labels": GLINER_LABELS,
        "threshold": threshold,
        "batch_size": batch_size,
        "max_chars": 700,
        "overlap_chars": 150,
    }

    config_path = output_dir / "configuration.json"

    if config_path.exists():
        saved_config = json.loads(config_path.read_text())
        if saved_config != config:
            raise ValueError(
                "Checkpoint configuration differs. "
                "Use a different output directory."
            )
    else:
        if list(output_dir.glob("batch_*.pkl")):
            raise ValueError("Checkpoint batches exist without configuration")
        config_path.write_text(json.dumps(config, indent=2))

    predictions = []

    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        checkpoint = output_dir / f"batch_{start:06d}.pkl"

        if checkpoint.exists():
            with checkpoint.open("rb") as f:
                batch_predictions = pickle.load(f)
            if len(batch_predictions) != end - start:
                raise ValueError(f"Invalid checkpoint: {checkpoint}")
        else:
            batch_predictions = [
                predict_document(model, text, threshold)
                for text in texts[start:end]
            ]

            save_pickle_atomic(batch_predictions, checkpoint)
            print(f"Saved documents {start + 1}–{end}", flush=True)

        predictions.extend(batch_predictions)

    final_path = output_dir / "test_predictions.pkl"
    save_pickle_atomic(predictions, final_path)

    print("Evaluation predictions saved:", final_path)
    return predictions



def load_gliner(model_path=MODEL_ID):
    """Load a pretrained GLiNER model."""
    model = GLiNER.from_pretrained(str(model_path))
    model.eval()
    return model


def save_gliner(model, output_dir):
    """Save model weights and configuration locally."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))



def predict_spans(model, text, labels=None, threshold=0.5):
    """Predict PII spans using our dataset's label names."""
    if labels is None:
        labels = list(GLINER_LABELS.values())

    predictions = model.predict_entities(
        text, labels, threshold=threshold
    )

    return [
        {
            "start": entity["start"],
            "end": entity["end"],
            "label": LABEL_TO_CATEGORY[entity["label"]]
        }
        for entity in predictions
    ]
