# PrivacyShield BiLSTM-CRF

## Architecture and training setup

The BiLSTM-CRF sequence tagger jointly trains a neural bidirectional LSTM encoder
with a PyTorch linear-chain CRF output layer (`src/Models/bilstm_crf.py`):

1. **Token representation**:
   - Lowercased word embeddings (`build_vocab` from `src/Preprocessing/word_preprocessing.py`, `<PAD>=0`, `<UNK>=1`), with optional word dropout (`0.05`) during training to encourage generalization on out-of-vocabulary entities.
   - **Cased character-level 1D CNN** (`CharCNNEncoder`) with kernel widths `(2, 3, 4)` and max-over-time pooling over `<BOW> + token + <EOW>` characters to capture prefixes, suffixes, mixed casing, digits, and punctuation patterns in unseen PII tokens.
   - **Orthographic features** (12 per-token shape/casing/digit/length indicators) projected via a linear + ReLU layer.
2. **Contextual encoder**:
   - Multi-layer bidirectional LSTM (`pack_padded_sequence` / `pad_packed_sequence` over variable-length documents) projecting contextual hidden states to per-token tag emission scores.
3. **Joint CRF layer (`LinearChainCRF`)**:
   - Learns start, end, and tag-to-tag transition weights jointly with the BiLSTM by minimizing exact sequence negative log-likelihood (`log_partition - gold_score`) via the forward algorithm, and decodes optimal tag sequences via Viterbi.
   - Does **not** reuse the standalone CRFsuite weights; the CRF baseline (`82.15%` held-out micro F1, `77.08%` held-out macro F1) serves as the comparison baseline.

## Shared preprocessing, split, and evaluation

To keep all models directly comparable, `src/Models/bilstm_crf_experiment.py` reuses:
- `load_partition` (`src/Preprocessing/data_loader.py`)
- `split_train_validation` (`src/Preprocessing/Splitting.py`) with the 80k/20k UID-grouped split (`seed=42`) and exact validation-text duplicate exclusion from fit
- `tokenize_with_offsets`, `build_vocab`, and `align_word_bio_with_offsets` (`src/Preprocessing/word_preprocessing.py`)
- `build_label_mapping` (`src/Preprocessing/label_mapping.py`)
- `bio_to_spans` and `evaluate_spans` (`src/evaluation.py`)

Vocabulary, character mapping, and label mapping are constructed strictly from the fit partition. Model checkpoints and hyperparameter configurations are selected on validation entity micro F1 before running the held-out test command.

## Run from the repository root

Install dependencies (including PyTorch):

```bash
python -m pip install -r requirements-bilstm.txt
python -m unittest discover -s tests -v
```

Run a quick pilot check (e.g., 1,000 UID groups) to verify pipeline and tuning speed:

```bash
python -u -m src.Models.bilstm_crf_experiment develop --data-dir data --run-dir runs/bilstm-pilot --presets bilstm_crf word_only_ablation --max-train-groups 1000 --epochs 8 --verbose
```

Run unrestricted 80k/20k development and validation selection (command used for recorded CPU run):

```bash
python -u -m src.Models.bilstm_crf_experiment develop --data-dir data --run-dir runs/bilstm-full --presets bilstm_crf --embedding-dim 80 --hidden-dim 192 --num-layers 1 --char-emb-dim 20 --char-num-filters 20 --dropout 0.30 --word-dropout 0.05 --lr 0.003 --epochs 3 --patience 3 --batch-size 48 --max-tokens-per-batch 12288 --max-train-seq-len 384 --verbose
```

After freezing the validation-selected checkpoint, evaluate once on the held-out 100k test set (including subgroup breakdowns across `locale`, `document_format`, `domain`, `document_length_tokens`, and `entity_frequency_tier`):

```bash
python -u -m src.Models.bilstm_crf_experiment test --data-dir data --run-dir runs/bilstm-full --batch-size 64 --max-tokens-per-batch 16384
```

## Recorded Nemotron-PII results

Aggregate validation, per-epoch, per-class, and subgroup metrics are recorded in [bilstm_crf_results.json](bilstm_crf_results.json).

### Validation progression (80,000 fit / 20,000 validation, seed 42)

| Epoch | Train Loss | Validation Micro F1 | Validation Macro F1 | Epoch Seconds |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.1182 | 0.9095 | 0.8998 | 3672.2 |
| 2 | 0.0281 | 0.9347 | 0.9315 | 4337.6 |
| 3 | 0.0205 | 0.9417 | 0.9390 | 6144.4 |

### Comparison against CRF baseline

| Model | Validation Micro F1 | Validation Macro F1 | Held-out Micro P | Held-out Micro R | Held-out Micro F1 | Held-out Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone CRF (`80000-full`) | 0.8313 | 0.7790 | 0.8728 | 0.7760 | 0.8215 | 0.7708 |
| BiLSTM-CRF (`80000-full-3ep`) | 0.9417 | 0.9390 | 0.9549 | 0.9156 | 0.9348 | 0.9392 |

On the 100,000-document held-out test set (850,340 gold spans), BiLSTM-CRF produced 778,583 exact true positives, 36,784 false positives, and 71,757 false negatives (`936.21s` scoring time on CPU). Across held-out subgroups, micro F1 was `0.9365` (`us`) vs `0.9331` (`intl`), `0.9535` (`unstructured`) vs `0.9199` (`structured`), and ranged from `0.8877` (`Sports`) to `0.9657` (`Life`) across all 29 test domains.

## Local inference

```python
from src.Models.bilstm_crf import BiLSTMCRFPredictor

predictor = BiLSTMCRFPredictor("runs/bilstm-full/bilstm_crf.pt")
spans = predictor.predict_spans("Contact: Sample Person")
```
