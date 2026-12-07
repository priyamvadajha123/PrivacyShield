# PrivacyShield

LLMs have become a part of our everyday life, and people increasingly upload documents and paste prompts into them without realizing how much sensitive information those inputs contain. Names, addresses, financial details, and health records can easily slip through, exposing users to privacy risks.

PrivacyShield is a PII detection system built to address this. It identifies the type of sensitive information in a text and assigns each detected entity an individual risk score, indicating how risky it would be to expose that information to an LLM. This lets users review and redact sensitive details before sharing their content.




## CRF baseline

The word-level CRF detects typed PII spans using the existing tokenizer and
BIO alignment. The experiment separates development from held-out evaluation.
See [the experiment notebook](code/03_CRF_Baseline.ipynb) and
[the CRF protocol](docs/crf_baseline.md) for commands, model intuition,
alignment diagnostics, and the shared scorer for other models.

The [optimization results](docs/crf_optimization_results.json) contain measured
Nemotron validation trials, held-out per-label metrics, and fit and inference timings.
See the protocol for matched optimizer comparisons, the held-out test gate,
and how to reproduce the feature ablations.

The unrestricted 80,000-document fit achieved 0.8313 validation micro F1
and 0.8215 held-out micro F1. Held-out macro F1 was 0.7708.




## BiLSTM-CRF

The PyTorch BiLSTM-CRF jointly trains lowercased word embeddings, a cased character-level CNN, token orthographic features, a bidirectional LSTM, and a linear-chain CRF output layer using the same tokenizer, BIO alignment, 80k/20k UID-grouped split (seed=42), and entity scorer (src/evaluation.py). See the BiLSTM-CRF notebook, the BiLSTM-CRF protocol, and the BiLSTM-CRF dependencies for architecture details and reproduction commands.

The BiLSTM-CRF results record epoch-by-epoch validation metrics, held-out per-class scores, and subgroup breakdowns across locales, document formats, document lengths, and domains.

The unrestricted 80,000-document, 3-epoch run achieved 0.9417 validation micro F1 (0.9390 macro F1) and 0.9348 held-out micro F1 (0.9549 precision, 0.9156 recall). Held-out macro F1 was 0.9392.
