"""PrivacyShield Streamlit UI for multi-model PII detection, 4-tier risk assessment, and redaction."""

from __future__ import annotations

import html
import importlib.util
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st

from src.redaction import (
    HF_PRESET_MODELS,
    ModelOption,
    POLICY_PRESETS,
    RISK_DISPLAY_NAMES,
    TIER_ACTIONS,
    TIER_COLORS,
    build_predictor,
    discover_available_models,
    get_policy_summary_rows,
    redact_text,
    resolve_and_annotate_spans,
)

PROJECT_ROOT = Path(__file__).resolve().parent

SAMPLE_PROMPTS: dict[str, str] = {
    "Custom Input": "",
    "LLM Debugging Prompt (API Key + Contact)": (
        "Help me debug why this API request is failing for John Miller (email: jmiller@acme.org, "
        "phone: 617-555-0182). We used API key sk_live_982341abcd in our Boston office at Acme Corp."
    ),
    "Personal & Financial Details (DistilBERT Notebook)": (
        "My name is Sarah Johnson. My email is sarah.johnson@example.com. "
        "My SSN is 123-45-6789. My bank account number is 9876543210. "
        "My credit card number is 4111 1111 1111 1111."
    ),
    "Structured Employee Form (DistilBERT Notebook)": (
        "EMPLOYEE INFORMATION FORM\n\n"
        "Full Name: Michael Anderson\n"
        "Date of Birth: 08/22/1998\n"
        "Email: michael.anderson@example.com\n"
        "Phone: 617-555-0198\n"
        "Employee ID: EMP-10245\n"
        "Department: Finance\n"
        "City: Boston"
    ),
    "JSON Record (DistilBERT Notebook)": (
        '{\n'
        '    "first_name": "Olivia",\n'
        '    "last_name": "Martinez",\n'
        '    "email": "olivia.martinez@example.com",\n'
        '    "phone_number": "415-555-0136",\n'
        '    "ssn": "987-65-4321",\n'
        '    "city": "San Francisco"\n'
        '}'
    ),
    "Healthcare Insurance Appeal (PHI + SSN + DOB)": (
        "Draft an insurance appeal letter for Maria Garcia, DOB 1984-07-19, SSN 123-45-6789, "
        "medical record number MRN-884210, treated in Seattle, Washington on 2025-03-14."
    ),
    "Customer Support Ticket (Payment Card + CVV)": (
        "Summarize this customer ticket: User lkernan reported an issue with credit debit card "
        "4532 1980 2231 4412, CVV 419, and bank routing number 271210785."
    ),
}

POLICY_DESCRIPTIONS: dict[str, str] = {
    "balanced": "Balanced — Auto-mask Critical & High; flag Medium for review; retain Context-dependent (Low).",
    "standard": "Standard — Mask Critical, High, & Medium; retain Context-dependent (Low) for LLM context.",
    "strict": "Strict — Mask all 4 tiers including Context-dependent (Low).",
    "custom": "Custom — Choose exactly which risk tiers to mask.",
}


def _package_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@st.cache_resource(show_spinner="Loading PII detection model...")
def _load_cached_predictor(
    model_key: str,
    model_path_str: str,
    model_id: str,
    description: str,
    display_name: str,
    gliner_threshold: float,
    hf_model_id: str,
    crf_feature_set: str,
    custom_path: str,
):
    option = ModelOption(
        key=model_key,
        display_name=display_name,
        description=description,
        path=Path(model_path_str) if model_path_str else None,
        model_id=model_id or None,
    )
    return build_predictor(
        option,
        gliner_threshold=gliner_threshold,
        hf_model_id=hf_model_id or None,
        crf_feature_set=crf_feature_set,
        custom_path=custom_path or None,
    )


def _render_highlighted_html(text: str, entities: list[dict]) -> str:
    """Render original text with color-coded inline PII badges."""
    parts: list[str] = []
    cursor = 0
    for ent in entities:
        start, end = ent["start"], ent["end"]
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))

        colors = TIER_COLORS[ent["risk"]]
        entity_text = html.escape(text[start:end])
        badge = html.escape(f"{ent['label']} · {ent['risk_display']}")
        status_tag = "MASKED" if ent.get("redacted") else "KEPT"
        parts.append(
            f"<span style=\"background:{colors['bg']};border:1px solid {colors['border']};"
            f"color:{colors['text']};border-radius:5px;padding:1px 5px;margin:0 1px;"
            f"display:inline-block;line-height:1.5;\">"
            f"<strong>{entity_text}</strong> "
            f"<span style=\"font-size:0.75em;opacity:0.85;\">[{badge} | {status_tag}]</span>"
            f"</span>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    body = "".join(parts).replace("\n", "<br>")
    return (
        "<div style=\"padding:14px 16px;border:1px solid #E5E7EB;border-radius:8px;"
        "background:#FAFAFA;font-family:ui-sans-serif,system-ui,sans-serif;"
        "font-size:0.95rem;line-height:1.8;white-space:pre-wrap;\">"
        f"{body}</div>"
    )


def _render_model_config_controls(
    selected_model: ModelOption,
    *,
    key_prefix: str = "primary",
) -> dict:
    """Render model-specific options and return loader configuration + readiness status."""
    missing_deps: list[str] = []
    gliner_threshold = 0.5
    hf_model_id = ""
    crf_feature_set = "full"
    custom_path = ""
    ready_note = ""
    blocking_error = ""

    if selected_model.key == "distilbert":
        for pkg in ("transformers", "torch"):
            if not _package_installed(pkg):
                missing_deps.append(pkg)
    elif selected_model.key == "gliner":
        if not _package_installed("gliner"):
            missing_deps.append("gliner")
        gliner_model_choice = st.selectbox(
            "GLiNER Model ID",
            options=["knowledgator/gliner-pii-base-v1.0", "Custom GLiNER model..."],
            key=f"{key_prefix}_gliner_choice",
        )
        if gliner_model_choice == "Custom GLiNER model...":
            hf_model_id = st.text_input(
                "Enter GLiNER Hugging Face ID",
                value="knowledgator/gliner-pii-base-v1.0",
                key=f"{key_prefix}_gliner_custom",
            )
        else:
            hf_model_id = gliner_model_choice
        gliner_threshold = st.slider(
            "GLiNER Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            key=f"{key_prefix}_gliner_thresh",
        )
        ready_note = "First run downloads weights from Hugging Face and caches them locally."
    elif selected_model.key == "hf_custom":
        for pkg in ("transformers", "torch"):
            if not _package_installed(pkg):
                missing_deps.append(pkg)
        preset = st.selectbox(
            "Hugging Face Model",
            options=HF_PRESET_MODELS + ["Custom model ID / local path..."],
            key=f"{key_prefix}_hf_preset",
        )
        if preset == "Custom model ID / local path...":
            hf_model_id = st.text_input(
                "Model ID or Local Path",
                value="iiiorg/piiranha-v1-detect-personal-information",
                key=f"{key_prefix}_hf_custom_id",
            )
        else:
            hf_model_id = preset
        ready_note = "External token labels are mapped onto PrivacyShield's 4-tier risk policy."
    elif selected_model.key == "bilstm_crf":
        if not _package_installed("torch"):
            missing_deps.append("torch")
        default_dir = str(selected_model.path if selected_model.path else (PROJECT_ROOT / "runs" / "bilstm-full" / "bilstm_crf.pt"))
        custom_path = st.text_input(
            "Checkpoint Directory or .pt Path",
            value=default_dir,
            key=f"{key_prefix}_bilstm_path",
        )
        p = Path(custom_path)
        if not p.exists():
            blocking_error = (
                "No BiLSTM-CRF checkpoint found at that path. Train one using "
                "`python -m src.Models.bilstm_crf_experiment develop ...` or point to an existing `.pt` file."
            )
    elif selected_model.key == "crf":
        if not _package_installed("pycrfsuite"):
            missing_deps.append("python-crfsuite")
        default_crf = str(selected_model.path if selected_model.path else (PROJECT_ROOT / "runs" / "crf-full" / "full.crfsuite"))
        custom_path = st.text_input(
            "CRF Model Path (.crfsuite)",
            value=default_crf,
            key=f"{key_prefix}_crf_path",
        )
        uploaded_crf = st.file_uploader(
            "Or upload a .crfsuite model",
            type=["crfsuite"],
            key=f"{key_prefix}_crf_upload",
        )
        if uploaded_crf is not None:
            tmp = NamedTemporaryFile(delete=False, suffix=".crfsuite")
            tmp.write(uploaded_crf.read())
            tmp.close()
            custom_path = tmp.name
        crf_feature_set = st.selectbox(
            "CRF Feature Set",
            options=["full", "no_context", "no_lexical", "shape_only"],
            index=0,
            key=f"{key_prefix}_crf_feats",
        )
        if not Path(custom_path).exists():
            blocking_error = (
                "No `.crfsuite` checkpoint found at that path. Train one using "
                "`python -m src.Models.crf_experiment develop ...` or upload a `.crfsuite` file."
            )

    if missing_deps:
        st.warning(
            "Missing dependencies: "
            + ", ".join(f"`{d}`" for d in missing_deps)
            + f"\n\nInstall with: `pip install {' '.join(missing_deps)}`"
        )
    elif blocking_error:
        st.warning(blocking_error)
    elif ready_note:
        st.caption(ready_note)

    return {
        "missing_deps": missing_deps,
        "blocking_error": blocking_error,
        "gliner_threshold": gliner_threshold,
        "hf_model_id": hf_model_id,
        "crf_feature_set": crf_feature_set,
        "custom_path": custom_path,
    }


def _run_model(model_option: ModelOption, cfg: dict, text: str) -> list[dict]:
    predictor = _load_cached_predictor(
        model_option.key,
        str(model_option.path) if model_option.path else "",
        model_option.model_id or "",
        model_option.description,
        model_option.display_name,
        cfg["gliner_threshold"],
        cfg["hf_model_id"],
        cfg["crf_feature_set"],
        cfg["custom_path"],
    )
    raw_spans = predictor(text)
    return resolve_and_annotate_spans(text, raw_spans)


def main() -> None:
    st.set_page_config(
        page_title="PrivacyShield — Multi-Model PII Redaction",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ PrivacyShield — Multi-Model PII Detection & Redaction")
    st.caption(
        "Detect sensitive PII/PHI entities across DistilBERT, GLiNER-PII, and other NER/PII models, "
        "assign a 4-tier risk level, review spans, and generate redacted text before sharing with external LLMs."
    )

    available_models = discover_available_models(PROJECT_ROOT)
    model_labels = {m.display_name: m for m in available_models}

    with st.sidebar:
        st.header("1. Detection Model")
        selected_model_name = st.selectbox("Primary Model", list(model_labels.keys()), index=0)
        selected_model = model_labels[selected_model_name]
        st.caption(selected_model.description)
        primary_cfg = _render_model_config_controls(selected_model, key_prefix="primary")

        st.divider()
        compare_enabled = st.checkbox("Compare with a second model", value=False)
        compare_model: ModelOption | None = None
        compare_cfg: dict | None = None
        if compare_enabled:
            other_names = [name for name in model_labels if name != selected_model_name]
            default_idx = next((i for i, n in enumerate(other_names) if "GLiNER" in n), 0)
            compare_name = st.selectbox("Comparison Model", other_names, index=default_idx)
            compare_model = model_labels[compare_name]
            st.caption(compare_model.description)
            compare_cfg = _render_model_config_controls(compare_model, key_prefix="compare")

        st.divider()
        st.header("2. Risk Redaction Policy")
        policy_choice = st.radio(
            "Policy Preset",
            options=["standard", "balanced", "strict", "custom"],
            format_func=lambda k: {
                "standard": "Standard (Critical, High, Medium)",
                "balanced": "Balanced (Critical, High)",
                "strict": "Strict (All 4 Tiers)",
                "custom": "Custom Tier Selection",
            }[k],
            index=0,
        )
        st.caption(POLICY_DESCRIPTIONS[policy_choice])

        if policy_choice == "custom":
            selected_tiers: set[str] = set()
            for tier in ["Critical", "High", "Medium", "Low"]:
                default_checked = tier in POLICY_PRESETS["standard"]
                if st.checkbox(f"{RISK_DISPLAY_NAMES[tier]} — {TIER_ACTIONS[tier]}", value=default_checked):
                    selected_tiers.add(tier)
        else:
            selected_tiers = set(POLICY_PRESETS[policy_choice])

        mask_style = st.selectbox(
            "Placeholder Style",
            options=["indexed", "typed", "blank"],
            format_func=lambda s: {
                "indexed": "Indexed Typed ([SSN_1], [EMAIL_1]) — Best for LLMs",
                "typed": "Typed ([SSN], [EMAIL])",
                "blank": "Generic ([REDACTED])",
            }[s],
            index=0,
        )

    col_sample, col_upload = st.columns([2, 1])
    with col_sample:
        sample_name = st.selectbox("Load Sample Prompt / Document", list(SAMPLE_PROMPTS.keys()), index=1)
    with col_upload:
        uploaded_file = st.file_uploader("Or upload a text file", type=["txt", "md", "csv", "log", "json"])

    if uploaded_file is not None:
        raw_input = uploaded_file.read().decode("utf-8", errors="replace")
    else:
        raw_input = SAMPLE_PROMPTS[sample_name]

    input_text = st.text_area(
        "Input Text / LLM Prompt",
        value=raw_input,
        height=170,
        placeholder="Paste a prompt, email, support ticket, or document to scan for PII...",
    )

    run_col, clear_col = st.columns([1, 5])
    with run_col:
        analyze_clicked = st.button("Scan & Redact", type="primary", width="stretch")
    with clear_col:
        if st.button("Reset Entity Overrides"):
            st.session_state.pop("entity_overrides", None)

    if analyze_clicked:
        if not input_text.strip():
            st.warning("Please enter or upload some text to scan.")
        elif primary_cfg["missing_deps"] or primary_cfg["blocking_error"]:
            st.error("Primary model is not ready. Check the sidebar for missing packages or checkpoint paths.")
        else:
            try:
                resolved = _run_model(selected_model, primary_cfg, input_text)
                st.session_state["scan_text"] = input_text
                st.session_state["scan_model"] = (
                    primary_cfg["hf_model_id"] or selected_model.display_name
                )
                st.session_state["scan_spans"] = resolved
                st.session_state["entity_overrides"] = {}

                if compare_enabled and compare_model is not None and compare_cfg is not None:
                    if compare_cfg["missing_deps"] or compare_cfg["blocking_error"]:
                        st.session_state.pop("compare_spans", None)
                        st.warning("Comparison model is not ready; showing primary model results only.")
                    else:
                        cmp_resolved = _run_model(compare_model, compare_cfg, input_text)
                        st.session_state["compare_model"] = (
                            compare_cfg["hf_model_id"] or compare_model.display_name
                        )
                        st.session_state["compare_spans"] = cmp_resolved
                else:
                    st.session_state.pop("compare_spans", None)
                    st.session_state.pop("compare_model", None)
            except Exception as exc:
                st.error(f"Model inference failed: {exc}")

    if "scan_spans" in st.session_state and st.session_state.get("scan_text") == input_text:
        spans = st.session_state["scan_spans"]
        overrides = st.session_state.get("entity_overrides", {})

        result = redact_text(
            input_text,
            spans,
            policy_mode="standard" if policy_choice == "custom" else policy_choice,
            custom_tiers=selected_tiers,
            mask_style=mask_style,
            entity_overrides=overrides,
        )

        st.caption(f"Active model: **{st.session_state.get('scan_model')}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detected Entities", len(result["entities"]))
        m2.metric("Masked", len(result["redacted_entities"]))
        m3.metric("Flagged (Medium Kept)", len(result["review_entities"]))
        m4.metric("Retained Context", len(result["retained_entities"]))

        tab_titles = [
            "Redacted Output (LLM-Ready)",
            "Highlighted Inspection",
            "Review & Override Entities",
            "4-Tier Risk Policy Reference",
            "Project Benchmarks",
        ]
        has_comparison = "compare_spans" in st.session_state
        if has_comparison:
            tab_titles.insert(3, "Side-by-Side Model Comparison")

        tabs = st.tabs(tab_titles)
        tab_redacted, tab_highlight, tab_review = tabs[0], tabs[1], tabs[2]
        tab_compare = tabs[3] if has_comparison else None
        tab_policy = tabs[4] if has_comparison else tabs[3]
        tab_bench = tabs[5] if has_comparison else tabs[4]

        with tab_redacted:
            st.subheader("Redacted Text")
            st.code(result["redacted_text"], language=None)

            dl1, dl2, _ = st.columns([1, 1, 3])
            with dl1:
                st.download_button(
                    "Download Redacted (.txt)",
                    data=result["redacted_text"],
                    file_name="redacted_prompt.txt",
                    mime="text/plain",
                    width="stretch",
                )
            with dl2:
                audit_payload = {
                    "model": st.session_state.get("scan_model"),
                    "policy_mode": policy_choice,
                    "mask_style": mask_style,
                    "redacted_text": result["redacted_text"],
                    "redaction_map": result["redaction_map"],
                    "entities": result["entities"],
                }
                st.download_button(
                    "Download Audit (.json)",
                    data=json.dumps(audit_payload, indent=2),
                    file_name="redaction_audit.json",
                    mime="application/json",
                    width="stretch",
                )

            with st.expander("Reversible Placeholder Mapping", expanded=bool(result["redaction_map"])):
                if result["redaction_map"]:
                    map_df = pd.DataFrame(
                        [{"Placeholder": k, "Original Value": v} for k, v in result["redaction_map"].items()]
                    )
                    st.dataframe(map_df, width="stretch", hide_index=True)
                else:
                    st.info("No entities were masked under the current policy.")

        with tab_highlight:
            st.subheader("Detected PII & Risk Highlights")
            if result["entities"]:
                st.markdown(
                    _render_highlighted_html(input_text, result["entities"]),
                    unsafe_allow_html=True,
                )
            else:
                st.info("No PII entities detected in the current text.")

        with tab_review:
            st.subheader("Entity-Level Review & Manual Overrides")
            st.caption("Toggle `Redact?` for any individual entity to override the active tier policy.")
            if result["entities"]:
                review_rows = [
                    {
                        "ID": ent["id"],
                        "Entity Text": ent["text"],
                        "PII Category": ent["label"],
                        "Risk Tier": ent["risk_display"],
                        "Default Action": ent["action"],
                        "Confidence": ent.get("score"),
                        "Redact?": ent["redacted"],
                        "Placeholder": ent["placeholder"],
                    }
                    for ent in result["entities"]
                ]
                review_df = pd.DataFrame(review_rows)
                edited_df = st.data_editor(
                    review_df,
                    width="stretch",
                    hide_index=True,
                    disabled=["ID", "Entity Text", "PII Category", "Risk Tier", "Default Action", "Confidence", "Placeholder"],
                    key="entity_review_editor",
                )
                new_overrides = {int(row["ID"]): bool(row["Redact?"]) for _, row in edited_df.iterrows()}
                if new_overrides != overrides:
                    st.session_state["entity_overrides"] = new_overrides
                    st.rerun()
            else:
                st.info("No entities detected to review.")

        if tab_compare is not None:
            with tab_compare:
                cmp_spans = st.session_state["compare_spans"]
                cmp_result = redact_text(
                    input_text,
                    cmp_spans,
                    policy_mode="standard" if policy_choice == "custom" else policy_choice,
                    custom_tiers=selected_tiers,
                    mask_style=mask_style,
                )
                left, right = st.columns(2)
                with left:
                    st.subheader(f"Primary: {st.session_state.get('scan_model')}")
                    st.caption(
                        f"Detected: {len(result['entities'])} | Masked: {len(result['redacted_entities'])}"
                    )
                    st.code(result["redacted_text"], language=None)
                    if result["entities"]:
                        st.dataframe(
                            pd.DataFrame(result["entities"])[["text", "label", "risk_display", "redacted"]],
                            width="stretch",
                            hide_index=True,
                        )
                with right:
                    st.subheader(f"Comparison: {st.session_state.get('compare_model')}")
                    st.caption(
                        f"Detected: {len(cmp_result['entities'])} | Masked: {len(cmp_result['redacted_entities'])}"
                    )
                    st.code(cmp_result["redacted_text"], language=None)
                    if cmp_result["entities"]:
                        st.dataframe(
                            pd.DataFrame(cmp_result["entities"])[["text", "label", "risk_display", "redacted"]],
                            width="stretch",
                            hide_index=True,
                        )

        with tab_policy:
            st.subheader("PrivacyShield 4-Tier Risk Assessment Policy")
            policy_df = pd.DataFrame(get_policy_summary_rows())
            st.dataframe(policy_df, width="stretch", hide_index=True)

        with tab_bench:
            st.subheader("Project Model Benchmarks (Recorded Evaluation Results)")
            figures_dir = PROJECT_ROOT / "report_figures"
            fig_files = [
                ("Overall Model Comparison", figures_dir / "01_overall_model_comparison.png"),
                ("Risk-Tier Performance (F1 & Precision)", figures_dir / "05_risk_tier_performance.png"),
                ("Subgroup Generalization", figures_dir / "03_subgroup_generalization.png"),
                ("Cross-Domain Generalization (29 Domains)", figures_dir / "04_cross_domain_29_domains.png"),
            ]
            shown = False
            for title, fig_path in fig_files:
                if fig_path.exists():
                    shown = True
                    st.markdown(f"**{title}**")
                    st.image(str(fig_path), width="stretch")
            if not shown:
                st.info("Run `python scripts/generate_report_figures.py` to generate benchmark charts.")
    else:
        st.info("Select your model(s) in the sidebar and click **Scan & Redact** above.")
        with st.expander("View PrivacyShield 4-Tier Risk Policy (55 Categories)"):
            st.dataframe(pd.DataFrame(get_policy_summary_rows()), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
