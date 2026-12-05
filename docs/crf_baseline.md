# PrivacyShield CRF baseline

## Run from the repository root

Use Python 3.12. Place the project's original Parquet files in `data/` with the
names `train.parquet` and `test.parquet`. Each needs `uid`, `text`, and the
existing Nemotron `spans` representation, including annotation text for the
integrity check. Development can run with only `train.parquet`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Optional development-only pilot with up to 2,000 fit UIDs and full validation
python -m src.Models.crf_experiment develop --data-dir data --run-dir runs/crf-pilot --max-train-groups 2000 --max-iterations 20

# Full validation comparison using fixed regularization and iteration budget
python -m src.Models.crf_experiment develop --data-dir data --run-dir runs/crf-full --score-train

# Run after the team freezes the configuration on validation
python -m src.Models.crf_experiment test --data-dir data --run-dir runs/crf-full
```

Each development run requires a fresh output directory. If memory or runtime
is limited, run the pilot first and run the full fit with
`--features full` in a new directory. That choice freezes the full feature set
for the final report and leaves the remaining full-scale ablations pending.
Set `CRF_RUN_DIR` to the desired results directory before starting Jupyter or
set it in the notebook. For notebook use, install `jupyterlab` in this
environment and run `python -m jupyterlab` from the repository root.

The model files and JSON reports are local. Treat model files as potentially
sensitive because CRFsuite can persist lexical feature names derived from
training text. The experiment reports aggregate counts, metrics, configuration,
package versions and file hashes. Avoid copying raw predictions or dataset
examples into shared notebook outputs.

## Model and split decisions

A linear-chain CRF scores a candidate tag sequence as the sum of token-level
feature weights and transition weights between neighboring tags. It turns that
score into a conditional probability by exponentiating and normalizing over
all tag sequences for the same input. CRFsuite uses dynamic programming for the
normalizer and Viterbi decoding for the highest-scoring tag sequence. L-BFGS or L2-SGD
fits the weights by maximizing conditional log-likelihood with L1 and L2
regularization. L-BFGS can use both penalties. L2-SGD uses L2 only. L1 encourages sparse weights and L2 shrinks large weights.
Training uses string BIO tags directly. The existing label mapping is built
from fit annotations for reporting and interoperability. It can include tags
that the fitted model never sees, which is why the report separately lists the
observed training tags.

Development reuses the original UID-grouped 80/20 split with seed 42.
If exact text spans the two partitions under different UIDs, fit excludes the
matching rows and keeps the validation set intact for comparison with teammate
models. The report records the number of such rows. Use
`development_split` if you want the same fitting rows for other models.
Template-level and near-duplicate leakage can still occur under distinct UIDs.
The held-out stage rejects exact UID or text overlap with the original
development source.

All ablations use the same fit and validation rows and optimizer settings.

| Feature set | Current token | Neighbor features |
| --- | --- | --- |
| `full` | Shape, case, digit flag, bounded length, lowercase token and affixes | Case, digit flag and lowercase token |
| `no_context` | Same as full | None |
| `no_lexical` | Shape, case, digit flag and bounded length | Case and digit flag |
| `shape_only` | Shape, case, digit flag and bounded length | None |

All variants keep start/end-of-document features and learn tag transitions.
Highest validation micro F1 selects the feature set, with ties settled by trial
order. Defaults list `full` first. The test command reloads the selected model
and verifies its hash and the training source hash. The experiment retains the
validated fit instead of refitting on validation rows. Run one final
configuration chosen from validation before viewing test scores. The CLI
cannot enforce a project-wide embargo across independently created run
directories. By default, optional regularization comparisons use separate
development runs. Choose among them on the same validation set.

## Alignment and interpreting metrics

The original word aligner assigns overlapping tokens to the first accepted
annotation in start/end order. The extended API also reports exact,
partial-boundary, invalid-offset, overlapping-annotation,
no-intersecting-token, and token-conflict outcomes. A partial match has BIO
supervision but decodes to a shifted boundary, including annotations with
leading or trailing whitespace. The round-trip metric decodes gold BIO and
compares to the original spans by `(start, end, label)`. Use this to quantify
loss induced by the chosen alignment policy. A flat BIO sequence cannot
represent nested entities or arbitrary sub-token boundaries.

Exact character scoring keeps all gold annotations. A prediction with a shifted
boundary typically produces both a false positive and a false negative.
Micro averages pool entity counts. Macro F1 averages classes supported by
gold, while per-class scores also list prediction-only classes. Compare
per-class support and observed training tags before interpreting rare-class
F1. Compare candidate validation results against each other, and training
metrics against validation metrics to look for overfitting. Large train/test
differences can reflect both model generalization and the original dataset's
domain and format shift. No uncertainty estimates or full subgroup analyses
have been run.

The uploaded script duplicated tokenization and alignment and printed example
raw text. Its pilot pass/fail count used a different tokenizer and a
fully-contained-token rule. The integrated diagnostics quantify failure
categories under the team's tokenizer, so the pilot count should be
recomputed before making any claim about how many failures remain.

## Interface for teammate models

```python
from src.evaluation import bio_to_spans, evaluate_spans

# All offsets are [start, end) in the original Python string.
predicted = [bio_to_spans(offsets, labels) for offsets, labels in token_outputs]
report = evaluate_spans(frame["parsed_spans"], predicted)
```

Pair documents in identical row order. Repeated UIDs can denote distinct
documents, so keep their predictions separate. Transformer callers should
remove special and masked tokens, reconcile overlapping windows and restore
document offsets first. Span-native models can directly pass one iterable of
`{"start": ..., "end": ..., "label": ...}` per document. The decoder repairs
an orphan or type-changing I tag by starting a new entity. To check gold
alignment invariants, use `repair=False`.

For local CRF inference, pass the feature set recorded in the run report.

```python
import json
from pathlib import Path
from src.Models.crf import CRFPredictor

run = Path("runs/crf-full")
selection = json.loads((run / "validation.json").read_text())
feature_set = selection["selected_feature_set"]
model = CRFPredictor(run / f"{feature_set}.crfsuite", feature_set)
spans = model.predict_spans("Contact: Sample Person")
```

## Dataset and validation alignment

The supplied Parquet files each contain 100,000 documents. Dataset SHA-256
hashes and Python package versions are recorded in the
[aggregate results](crf_optimization_results.json). The evaluation environment
had nine visible CPU cores, 9.7 GiB of RAM, and 19 GiB of free workspace
storage at startup. Training is single-process in the native library. Running
several trials concurrently affects elapsed time.

The existing UID-grouped split produced 80,000 fit documents and 20,000
validation documents with zero exact text copies across the split. Validation
contained 165,034 gold spans. The word aligner preserved 164,736 exactly,
accepted 287 with shifted boundaries, and skipped 11 (nine annotation
overlaps and two token conflicts). The gold BIO round trip had 0.998228
micro F1, with 177 documents containing an alignment failure. The most
affected class was occupation, with 173 exact-match misses. Gold support was
uneven, from 461 unique IDs to 17,003 company names, motivating macro
metrics alongside micro scores.

The existing synthetic fixtures remain in the test suite for engineering
verification. The checked-in experiment scores come from the uploaded
Nemotron data.

## Optimizer and diagnostic runs

`--optimizer lbfgs` supports `--c1` and `--c2`. L2-SGD
supports `--c2` and rejects `--c1`. Without `--eta`, L2-SGD
uses native learning-rate calibration. With `--eta 0.005`, it attempts
one calibration trial starting at 0.005, then applies the native decay
schedule. Use `--verbose` to capture the selected rate, per-epoch losses,
and native calibration warnings. The report records parameters read back
from the configured trainer. SGD shuffles internally and the Python binding
does not expose a seed, so reruns can vary even with identical data,
partitioning, and settings. Model hashes identify the artifacts that were
actually scored.

The optimizer changes across the historical experiments were accompanied
by a regularization change. L2-SGD minimizes conditional negative
log-likelihood with L2 regularization. In CRFsuite, its update rate is
`eta(t) = 1 / (lambda * (t0 + t))` where `lambda = 2 * c2 / N`.
For identical initial rates, increasing N weakens the decay per update,
while providing more updates per epoch. A rate that calibrates successfully
on the calibration sample can still be too large for the variety of
documents encountered during training. Inspect the loss trace and predicted
positive count together. The native trainer restores the weights from the
epoch with lowest online loss, a criterion that differs from validation
entity F1. A dominant outside tag makes token accuracy particularly weak
evidence of PII detection.

The largest real-data runs are CPU and memory intensive. Each training
instance is stored in the native trainer. The loader projects only text,
UID and spans for CRF development. Inference can parallelize over documents
with `--score-workers` while preserving document order and scorer semantics.
The configuration and each completed validation trial are written
incrementally. A fresh run directory is required for every invocation.
Capture stdout and stderr in an ignored log to preserve the in-flight native
optimizer trace.

Example diagnostic runs. All use the same 20,000-document validation fold.

```bash
mkdir -p runs/optimization
export OPENBLAS_NUM_THREADS=1
python -u -m src.Models.crf_experiment develop --data-dir data --run-dir runs/optimization/250-lbfgs --features full --max-train-groups 250 --max-iterations 10 --optimizer lbfgs --c1 0 --score-train --verbose > runs/optimization/250-lbfgs.log 2>&1
python -u -m src.Models.crf_experiment develop --data-dir data --run-dir runs/optimization/250-auto --features full --max-train-groups 250 --max-iterations 10 --optimizer l2sgd --score-train --verbose > runs/optimization/250-auto.log 2>&1
python -u -m src.Models.crf_experiment develop --data-dir data --run-dir runs/optimization/250-eta --features full --max-train-groups 250 --max-iterations 10 --optimizer l2sgd --eta 0.005 --score-train --verbose > runs/optimization/250-eta.log 2>&1
python -u -m src.Models.crf_experiment develop --data-dir data --run-dir runs/optimization/5000-eta005 --features full --max-train-groups 5000 --max-iterations 5 --optimizer l2sgd --eta 0.005 --score-train --score-workers 3 --verbose > runs/optimization/5000-eta005.log 2>&1
```
