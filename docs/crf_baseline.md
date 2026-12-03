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
normalizer and Viterbi decoding for the highest-scoring tag sequence. L-BFGS
fits the weights by maximizing conditional log-likelihood with L1 and L2
regularization. L1 encourages sparse weights and L2 shrinks large weights.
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

## Experiment status

Eight automated tests and a separate local synthetic Parquet run exercised
alignment, exact scoring, fit, persistence, all four ablations and held-out
evaluation. The synthetic fixture has repeated UID groups, deliberately
distinct training/test IDs and simple token-shape cues. All variants scored
1.00 validation micro F1 over 16 annotated spans; the selected `full` model
scored 1.00 held-out micro F1 over 12 spans. These are smoke-test results from
a small hand-built fixture. They establish pipeline correctness for the tested
cases and carry no evidence about Nemotron performance or the comparative
value of the feature groups. Full-corpus training, ablation, alignment counts,
per-class results and final test scoring are pending access to the Parquet files.

A separate controlled validation-only experiment used 50 UID groups, each
with the same value observed after two different cue words that determine
its label. The validation fold contained 20 entities. Full features scored
1.00 micro F1, and each ablation scored 0.50. This checks that lexical neighbor
features resolve an ambiguity deliberately built into the fixture. The test
suite reproduces both synthetic experiments.
