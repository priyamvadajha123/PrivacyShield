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

# Matched feature ablations on 2,000 fit documents
python -m src.Models.crf_experiment develop --data-dir data --run-dir runs/crf-ablation --max-train-groups 1000 --max-iterations 5 --optimizer l2sgd --eta 0.005 --score-train --score-workers 4 --verbose

# Unrestricted validation fit using the chosen stable pilot configuration
python -m src.Models.crf_experiment develop --data-dir data --run-dir runs/crf-full --features full --max-iterations 1 --optimizer l2sgd --eta 0.005 --score-train --score-workers 7 --verbose

# Run after freezing the unrestricted validation model
python -m src.Models.crf_experiment test --data-dir data --run-dir runs/crf-full --score-workers 7
```

Each development run requires a fresh output directory. One unrestricted
pass presents 80,000 documents to the optimizer. This exceeds the 50,000
updates scheduled in the five-pass 10,000-document run. One pass is a CPU
budget decision and provides no claim of convergence. Full-size feature
ablations remain a separate experiment. Use a separate CLI process for
each variant to reproduce the recorded ablations as closely as possible.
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


## Interpreting the optimization trials

The uploaded history reported one zero-prediction 10,000-document run after
ten epochs. The new 10,000-document fixed-rate run produced 141,902 predicted
entities after five epochs, with 0.8464 precision, 0.7278 recall and 0.7826
F1 on validation. This shows the larger subset can learn, while leaving
the exact cause of the earlier zero-output model unresolved. The matched auto-calibrated run selected 0.0125 after a recovered
overflow during calibration. It scored 0.6485 validation micro F1 and
produced 126,018 predicted entities, so the historical zero-prediction
outcome did not recur in five epochs. The fixed-rate loss rose between
epochs two and three and fell again by epoch five. Lowering
the initial rate avoided calibration overflow at the tested scales but did not
make training loss monotonic. Train and predict both use the same feature
function. Exact span scoring on the persisted models detected viable outputs
without any change to the evaluation method.

At 2,000 fit documents, about 86% of gold tokens were outside entities.
The fixed-rate 0.005 run predicted about 113,000 validation entities, compared
with about 70,000 at 0.001 under the same five-pass budget. The latter was
more conservative and had lower entity recall. With full features the
native feature count grew from 50,476 at 500 fit documents to 98,171 at
2,000 and 232,867 at 10,000. Observed BIO tags grew much more slowly.
This growth makes a fixed iteration count an increasingly expensive
comparison and makes long documents and expanded features relevant to
runtime and numerical stability.

Under the matched 2,000-document ablation, removing context reduced
micro F1 by 0.1133 and removing lexical features reduced it by 0.4162.
The shape-only F1 was 0.2145. These are conditional effects under the
tested feature combinations, training budget and domain split. They
do not isolate every interaction or imply the same effect at 80,000
documents. A larger ablation should retain the same fit rows, optimizer
settings, budget and validation fold across variants.


The 2,000-document regularization control changed only L2 strength from
0.1 to 10. Validation micro F1 fell from 0.6514 to 0.5958. Precision rose
from 0.8025 to 0.8151 while recall fell from 0.5482 to 0.4695. This
justifies keeping C2 at 0.1 for the unrestricted run under the tested
budget. It does not establish a global optimum.

The recorded runs use normalized token length (capped length divided by 30).
These trials hold that normalization constant, so they provide no new
isolated estimate of the effect of scaling. Run IDs beginning with 250,
1000, and 5000 refer to UID counts (500, 2,000, and 10,000 documents).
The aggregate records the limit, optimizer, native settings, number of passes
and worker count for each run. Reproduce an individual row by passing those
settings with its feature set to `develop`, using `--score-train --verbose`.
A missing SGD rate uses automatic calibration. Every ablation in the
1000 series used C2 of 0.1, five passes, and a starting rate of 0.005.

## Completed optimization experiments

| Run | Fit documents | Passes | Fit seconds | Validation P | Validation R | Validation F1 | Validation macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `250-auto` | 500 | 10 | 42.6 | 0.8094 | 0.5580 | 0.6606 | 0.5276 |
| `250-eta` | 500 | 10 | 21.9 | 0.7811 | 0.4228 | 0.5487 | 0.3232 |
| `250-lbfgs` | 500 | 10 | 22.6 | 0.1843 | 0.0573 | 0.0874 | 0.0070 |
| `1000-c2-10` | 2,000 | 5 | 49.4 | 0.8151 | 0.4695 | 0.5958 | 0.3865 |
| `1000-eta001` | 2,000 | 5 | 66.6 | 0.7327 | 0.3100 | 0.4356 | 0.1794 |
| `1000-eta005` | 2,000 | 5 | 62.9 | 0.8025 | 0.5482 | 0.6514 | 0.4861 |
| `1000-no_context` | 2,000 | 5 | 52.9 | 0.7755 | 0.4120 | 0.5381 | 0.3508 |
| `1000-no_lexical` | 2,000 | 5 | 60.1 | 0.4600 | 0.1581 | 0.2353 | 0.1295 |
| `1000-shape_only` | 2,000 | 5 | 41.4 | 0.4440 | 0.1414 | 0.2145 | 0.1074 |
| `5000-auto` | 10,000 | 5 | 303.6 | 0.7489 | 0.5718 | 0.6485 | 0.5930 |
| `5000-eta005` | 10,000 | 5 | 218.2 | 0.8464 | 0.7278 | 0.7826 | 0.7118 |
| `80000-full` | 80,000 | 1 | 549.9 | 0.8692 | 0.7967 | 0.8313 | 0.7790 |


Fit seconds include token feature extraction, native training and model
serialization. They exclude the initial data load, split and alignment audit.
Validation inference timings in the aggregate include tokenization, BIO
decoding and exact scoring. Comparing elapsed times across trials also
requires accounting for worker counts and concurrent load.

The unrestricted run generated 819,539 features and fit all 80,000
development-training documents in 549.9 seconds. The native SGD epoch
took 303.2 seconds. Validation scoring took 23.7 seconds, and training
scoring took 79.8 seconds with seven workers. The complete development
command took 11 minutes and 21 seconds. The model file was 48.1 MB.
Training micro precision, recall and F1 were 0.8736, 0.8033 and 0.8370.
Validation micro F1 was 0.8313, a train–validation gap of 0.0056.
Validation macro F1 of 0.7790 trails micro F1, and some classes had much
lower F1 than the pooled score. Examples include unique ID (0.204),
username (0.322), and national ID (0.368). Email reached 0.968.

## Final held-out results

The validation-selected checkpoint was frozen before scoring the supplied
100,000-document test set. The evaluation verified the persisted model hash,
the training-file hash, and disjointness from development by UID and exact
text. The original test annotations supplied 850,340 gold entities.

| Split and averaging | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Fit micro | 0.8736 | 0.8033 | 0.8370 |
| Validation micro | 0.8692 | 0.7967 | 0.8313 |
| Validation macro | 0.8541 | 0.7454 | 0.7790 |
| Held-out micro | 0.8728 | 0.7760 | 0.8215 |
| Held-out macro | 0.8449 | 0.7389 | 0.7708 |

The validation-to-test micro F1 gap was 0.0098. Precision rose by 0.0037
while recall fell by 0.0207. On test there were 659,829 exact true positives,
96,147 false positives and 190,511 false negatives. Occupation contributed
the largest absolute number of misses (23,881 of 36,888 gold spans).
Unique ID had the lowest test F1 (0.093 over 1,777 spans). Username
scored 0.330 over 15,800 spans. These errors indicate that weak recall
extends beyond very rare categories. The aggregate report gives exact
precision, recall, F1 and support for all 55 categories.

The held-out gold BIO round trip reached 0.998246 micro F1. It preserved
848,813 exact spans, accepted 1,456 with shifted boundaries, and skipped
71 (24 overlapping annotations and 47 token conflicts). This alignment
profile explains only a small share of the final gap. The run does not
estimate separate effects of domain, locale, and document format on
generalization.

Held-out scoring took 96.0 seconds with seven workers and 122.7 seconds
end to end. Those measurements describe this execution environment and
model. One unrestricted pass provides a usable baseline. Convergence
and full-size ablations remain unmeasured.
