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

The PyTorch BiLSTM-CRF jointly trains lowercased word embeddings (128-dim, 50,002-token vocabulary), a single-layer bidirectional LSTM (256-dim hidden state, 0.33 dropout), a linear emission projection, and a linear-chain CRF output layer using word_preprocessing.py, label_mapping.py, the 80k/20k UID-grouped split (random_state=42), and exact entity/span evaluation in src/Evaluation/entity_metrics.py.

Trained for 5 epochs on all 80,000 training records (max_len=256, batch_size=128, lr=0.003), it achieved 0.9487 token-aligned validation micro-F1 (0.9454 macro-F1) and 0.9439 exact character-span validation micro-F1. On the full 100,000-document held-out test set (max_len=None, 850,340 gold entities), it achieved 0.9320 micro-F1 (0.9434 precision, 0.9209 recall) and 0.9363 macro-F1, with subgroup breakdowns across domains, locales, document types, document lengths, 55 PII categories, and the 4-tier risk policy.

## DistilBERT

The DistilBERT model fine-tunes a pretrained transformer language model with a token-classification layer on top, using the same label mapping, 80k/20k UID-grouped split (random_state=42), and exact entity/span evaluation as the BiLSTM-CRF. Fine-tuned for 3 epochs on all 80,000 training records, it achieved 0.9546 token-aligned validation micro-F1 and 0.9532 exact character-span validation micro-F1 (0.9520 macro-F1). On the full 100,000-document held-out test set (850,340 gold entities), it achieved 0.9509 micro-F1 (0.9518 precision, 0.9501 recall) and 0.9530 macro-F1, with subgroup breakdowns across domains, locales, document types, document lengths, 55 PII categories, and the 4-tier risk policy.

## GLiNER-PII (Pretrained External Benchmark)
We used the pretrained knowledgator/gliner-pii-base-v1.0 model as a baseline to detect 55 PII/PHI categories. Long documents were split into overlapping chunks to avoid missing information, and predictions were matched to Nemotron-PII categories and evaluated using exact character spans.

On the 10,002-document test subset (85,604 entities), GLiNER achieved 0.6948 micro-F1, with 0.8091 precision and 0.6088 recall. It performed below CRF (0.8071), BiLSTM-CRF (0.9333), and fine-tuned DistilBERT (0.9517). Performance also decreased on longer documents, with lower detection rates for Critical-risk entities (57.35% missed). These results show that models trained specifically on Nemotron-PII perform better than the pretrained GLiNER baseline.
