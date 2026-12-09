
"""Project-defined sensitivity mapping for the 55 PII categories."""

RISK_GROUPS = {
    "Critical": [
        "api_key", "password", "pin", "cvv", "ssn", "http_cookie"
    ],
    "High": [
        "account_number", "bank_routing_number",
        "biometric_identifier", "credit_debit_card",
        "national_id", "tax_id", "medical_record_number",
        "health_plan_beneficiary_number", "blood_type",
        "political_view", "race_ethnicity", "religious_belief",
        "sexuality", "certificate_license_number", "swift_bic"
    ],
    "Medium": [
        "first_name", "last_name", "email", "phone_number",
        "fax_number", "user_name", "customer_id", "employee_id",
        "unique_id", "device_identifier", "mac_address", "ipv4",
        "ipv6", "license_plate", "vehicle_identifier",
        "street_address", "date_of_birth", "coordinate", "postcode"
    ],
    "Low": [
        "age", "city", "company_name", "country", "county",
        "date", "date_time", "education_level",
        "employment_status", "gender", "language",
        "occupation", "state", "time", "url"
    ]
}

RISK_MAPPING = {
    category: risk
    for risk, categories in RISK_GROUPS.items()
    for category in categories
}


def get_risk_level(pii_category):
    """Return the project-defined risk level for a PII category."""
    if pii_category not in RISK_MAPPING:
        raise ValueError(f"Unknown PII category: {pii_category}")
    return RISK_MAPPING[pii_category]


def validate_risk_mapping(categories):
    """Check that the mapping covers exactly the supplied PII labels."""
    categories = set(categories)
    mapped = set(RISK_MAPPING)

    duplicates = (
        sum(len(values) for values in RISK_GROUPS.values())
        != len(RISK_MAPPING)
    )

    if duplicates or categories != mapped:
        raise ValueError(
            f"Duplicate categories: {duplicates}; "
            f"Missing: {categories - mapped}; "
            f"Unknown: {mapped - categories}"
        )

    return True
