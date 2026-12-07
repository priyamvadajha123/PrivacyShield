"""Run BiLSTM-CRF development and held-out evaluation as separate commands."""

import argparse
from collections import Counter, defaultdict
import gc
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch

from src.Models.bilstm_crf import (
    BiLSTMCRF,
    BiLSTMCRFPredictor,
    build_char_vocab,
    collate_batch,
    encode_token_chars,
    iter_bucketed_batches,
    save_checkpoint,
    token_orthographic_features,
)
from src.Preprocessing.Splitting import split_train_validation
from src.Preprocessing.Span_utils import validate_dataset_spans
from src.Preprocessing.data_loader import load_partition
from src.Preprocessing.label_mapping import build_label_mapping
from src.Preprocessing.word_preprocessing import (
    UNK_TOKEN,
    align_word_bio_with_offsets,
    build_vocab,
    tokenize_with_offsets,
)
from src.evaluation import bio_to_spans, evaluate_spans

FIT_COLUMNS = ("uid", "text", "spans")
OPTIONAL_METADATA_COLUMNS = ("domain", "document_format", "locale")
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.20
DEPENDENCIES = ("pandas", "numpy", "pyarrow", "scikit-learn", "torch")

PRESET_CONFIGS = {
    "bilstm_crf": {
        "embedding_dim": 100,
        "hidden_dim": 256,
        "num_layers": 2,
        "char_emb_dim": 30,
        "char_num_filters": 30,
        "char_kernel_sizes": (2, 3, 4),
        "use_ortho": True,
        "ortho_proj_dim": 16,
        "dropout": 0.35,
        "word_dropout": 0.05,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
    "bilstm_crf_large": {
        "embedding_dim": 128,
        "hidden_dim": 384,
        "num_layers": 2,
        "char_emb_dim": 40,
        "char_num_filters": 40,
        "char_kernel_sizes": (2, 3, 4),
        "use_ortho": True,
        "ortho_proj_dim": 16,
        "dropout": 0.40,
        "word_dropout": 0.05,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
    "no_ortho_ablation": {
        "embedding_dim": 100,
        "hidden_dim": 256,
        "num_layers": 2,
        "char_emb_dim": 30,
        "char_num_filters": 30,
        "char_kernel_sizes": (2, 3, 4),
        "use_ortho": False,
        "ortho_proj_dim": 0,
        "dropout": 0.35,
        "word_dropout": 0.05,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
    "word_only_ablation": {
        "embedding_dim": 100,
        "hidden_dim": 256,
        "num_layers": 2,
        "char_emb_dim": 0,
        "char_num_filters": 0,
        "char_kernel_sizes": (2, 3, 4),
        "use_ortho": False,
        "ortho_proj_dim": 0,
        "dropout": 0.35,
        "word_dropout": 0.0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
}


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _groups(frame):
    if frame["uid"].isna().any():
        raise ValueError("Missing UID in experiment data")
    return set(frame["uid"])


def _available_columns(parquet_path, required=FIT_COLUMNS, optional=OPTIONAL_METADATA_COLUMNS):
    names = set(pq.read_schema(parquet_path).names)
    cols = list(required)
    for col in optional:
        if col in names and col not in cols:
            cols.append(col)
    return tuple(cols)


def development_split(source):
    """Keep the team split and exclude exact validation-text copies from fit."""
    _groups(source)
    train, validation = split_train_validation(
        source, test_size=VALIDATION_FRACTION, random_state=SPLIT_SEED
    )
    repeated = train["text"].isin(set(validation["text"]))
    return train.loc[~repeated].reset_index(drop=True), validation.reset_index(drop=True), int(repeated.sum())


def alignment_report(frame):
    """Count alignment outcomes by class and round-trip against original gold."""
    counts = Counter()
    by_label = defaultdict(Counter)
    failed_documents = 0

    def reconstructed():
        nonlocal failed_documents
        for row in frame.itertuples(index=False):
            _, offsets, labels, outcomes = align_word_bio_with_offsets(row.text, row.parsed_spans)
            for label, status in outcomes:
                counts[status] += 1
                by_label[label][status] += 1
            failed_documents += any(status != "exact" for _, status in outcomes)
            yield bio_to_spans(offsets, labels, repair=False)

    round_trip = evaluate_spans(frame["parsed_spans"], reconstructed())
    return {
        "documents": len(frame),
        "documents_with_alignment_failures": failed_documents,
        "outcomes": dict(counts),
        "outcomes_by_class": {label: dict(c) for label, c in by_label.items()},
        "annotation_integrity": validate_dataset_spans(frame),
        "gold_bio_round_trip": round_trip,
    }


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _add_macro(report):
    supported = [scores for scores in report["per_class"].values() if scores["support"]]
    report["macro"] = {
        key: sum(scores[key] for scores in supported) / len(supported) if supported else 0.0
        for key in ("precision", "recall", "f1")
    }
    return report


def _length_bucket(token_count):
    if token_count <= 100:
        return "001-100"
    if token_count <= 250:
        return "101-250"
    if token_count <= 500:
        return "251-500"
    return "501+"


def _frequency_tier_summary(per_class):
    tiers = {"rare (<100)": [], "medium (100-999)": [], "frequent (>=1000)": []}
    for label, stats in per_class.items():
        support = stats["support"]
        if support == 0:
            continue
        if support < 100:
            tiers["rare (<100)"].append((label, stats))
        elif support < 1000:
            tiers["medium (100-999)"].append((label, stats))
        else:
            tiers["frequent (>=1000)"].append((label, stats))

    summary = {}
    for tier_name, items in tiers.items():
        if not items:
            continue
        tp = sum(stats["tp"] for _, stats in items)
        fp = sum(stats["fp"] for _, stats in items)
        fn = sum(stats["fn"] for _, stats in items)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        macro_f1 = sum(stats["f1"] for _, stats in items) / len(items)
        summary[tier_name] = {
            "categories": len(items),
            "support": tp + fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "macro_f1": macro_f1,
        }
    return summary


def compute_subgroup_metrics(frame, predicted_spans, token_lengths):
    """Evaluate entity-level metrics across metadata, length, and frequency subgroups."""
    gold_spans = list(frame["parsed_spans"])
    subgroups = {}

    for column in ("locale", "document_format", "domain"):
        if column not in frame.columns:
            continue
        grouped_indices = defaultdict(list)
        for idx, value in enumerate(frame[column].tolist()):
            key = "<missing>" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
            grouped_indices[key].append(idx)
        column_scores = {}
        for key in sorted(grouped_indices):
            idxs = grouped_indices[key]
            sub_report = evaluate_spans(
                [gold_spans[i] for i in idxs],
                [predicted_spans[i] for i in idxs],
            )
            column_scores[key] = {
                "documents": len(idxs),
                "micro": sub_report["micro"],
                "macro_f1": sub_report["macro_f1"],
            }
        subgroups[column] = column_scores

    length_groups = defaultdict(list)
    for idx, tok_len in enumerate(token_lengths):
        length_groups[_length_bucket(tok_len)].append(idx)
    subgroups["document_length_tokens"] = {}
    for bucket in sorted(length_groups):
        idxs = length_groups[bucket]
        sub_report = evaluate_spans(
            [gold_spans[i] for i in idxs],
            [predicted_spans[i] for i in idxs],
        )
        subgroups["document_length_tokens"][bucket] = {
            "documents": len(idxs),
            "micro": sub_report["micro"],
            "macro_f1": sub_report["macro_f1"],
        }

    overall = evaluate_spans(gold_spans, predicted_spans)
    subgroups["entity_frequency_tier"] = _frequency_tier_summary(overall["per_class"])
    return subgroups


def _chunk_training_records(records, o_id, max_seq_len):
    """Split long training documents at O-tag boundaries to bound CRF sequence length."""
    if not max_seq_len or max_seq_len < 1:
        return records
    chunked = []
    for rec in records:
        tokens = rec["tokens"]
        n = len(tokens)
        if n <= max_seq_len:
            chunked.append(rec)
            continue
        tag_ids = rec["tag_ids"]
        word_ids = rec["word_ids"]
        start = 0
        while start < n:
            end = min(start + max_seq_len, n)
            if end < n:
                cut = end
                min_cut = start + max(1, max_seq_len // 4)
                while cut > min_cut and tag_ids[cut] != o_id:
                    cut -= 1
                end = cut
            chunked.append({
                "doc_idx": rec["doc_idx"],
                "tokens": tokens[start:end],
                "offsets": None,
                "word_ids": word_ids[start:end],
                "tag_ids": tag_ids[start:end],
            })
            start = end
    return chunked


def _prepare_dataset(frame, word2idx, *, label2id=None, is_training=False):
    """Tokenize and align documents once for fast multi-epoch / multi-trial runs."""
    unk_id = word2idx[UNK_TOKEN]
    records = []
    observed_bio = Counter()
    skipped_empty = 0
    for doc_idx, row in enumerate(frame.itertuples(index=False)):
        if is_training:
            tokens, offsets, labels, _ = align_word_bio_with_offsets(row.text, row.parsed_spans)
            if not tokens:
                skipped_empty += 1
                continue
            observed_bio.update(labels)
            tag_ids = [label2id[label] for label in labels] if label2id is not None else None
        else:
            tokens, offsets = tokenize_with_offsets(row.text)
            tag_ids = None

        word_ids = [word2idx.get(tok.lower(), unk_id) for tok in tokens]
        records.append({
            "doc_idx": doc_idx,
            "tokens": tokens,
            "offsets": None if is_training else offsets,
            "word_ids": word_ids,
            "tag_ids": tag_ids,
        })
    return records, observed_bio, skipped_empty


class _FeatureCache:
    """Bounded per-token cache to avoid recomputing cased char IDs and ortho arrays."""

    def __init__(self, char2idx, *, max_entries=500000):
        self.char2idx = char2idx
        self.max_entries = max_entries
        self._chars = {}
        self._ortho = {}

    def chars_for_tokens(self, tokens):
        out = []
        for tok in tokens:
            cached = self._chars.get(tok)
            if cached is None:
                cached = encode_token_chars(tok, self.char2idx)
                if len(self._chars) < self.max_entries:
                    self._chars[tok] = cached
            out.append(cached)
        return out

    def ortho_for_tokens(self, tokens):
        if not tokens:
            return np.zeros((0, 12), dtype=np.float32)
        rows = []
        missing = []
        missing_pos = []
        for pos, tok in enumerate(tokens):
            cached = self._ortho.get(tok)
            if cached is not None:
                rows.append(cached)
            else:
                rows.append(None)
                missing.append(tok)
                missing_pos.append(pos)
        if missing:
            computed = token_orthographic_features(missing)
            for k, pos in enumerate(missing_pos):
                vec = computed[k]
                rows[pos] = vec
                tok = missing[k]
                if len(self._ortho) < self.max_entries:
                    self._ortho[tok] = vec
        return np.stack(rows, axis=0)


def _collate_prepared(examples, word2idx, char2idx, feature_cache, *, include_tags=False,
                      use_char=True, use_ortho=True):
    prepared = []
    for ex in examples:
        item = {
            "tokens": ex["tokens"],
            "word_ids": ex["word_ids"],
        }
        if use_char:
            item["char_ids"] = feature_cache.chars_for_tokens(ex["tokens"])
        if use_ortho:
            item["ortho"] = feature_cache.ortho_for_tokens(ex["tokens"])
        if include_tags:
            item["tag_ids"] = ex["tag_ids"]
        prepared.append(item)

    return collate_batch(
        prepared,
        word2idx,
        char2idx,
        label2id={} if include_tags else None,
        use_char=use_char,
        use_ortho=use_ortho,
    )


def _predict_prepared(model, records, total_docs, word2idx, char2idx, id2label, feature_cache,
                      device, *, batch_size=64, max_tokens_per_batch=16384):
    """Run batched Viterbi decoding over prepared records and preserve document order."""
    predicted_spans = [[] for _ in range(total_docs)]
    non_empty = [rec for rec in records if rec["tokens"]]
    if not non_empty:
        return predicted_spans

    lengths = [len(rec["tokens"]) for rec in non_empty]
    use_char = model.char_encoder is not None
    use_ortho = model.use_ortho

    model.eval()
    with torch.no_grad():
        for batch_indices in iter_bucketed_batches(
            lengths,
            max_batch_size=batch_size,
            max_tokens_per_batch=max_tokens_per_batch,
            shuffle=False,
        ):
            batch_recs = [non_empty[i] for i in batch_indices]
            batch = _collate_prepared(
                batch_recs,
                word2idx,
                char2idx,
                feature_cache,
                include_tags=False,
                use_char=use_char,
                use_ortho=use_ortho,
            )
            word_ids = batch["word_ids"].to(device)
            mask = batch["mask"].to(device)
            char_ids = batch["char_ids"].to(device) if batch["char_ids"] is not None else None
            ortho_feats = batch["ortho_feats"].to(device) if batch["ortho_feats"] is not None else None

            pred_tag_ids = model.decode(word_ids, mask, char_ids=char_ids, ortho_feats=ortho_feats)
            for rec, tag_ids in zip(batch_recs, pred_tag_ids):
                labels = [id2label[tid] for tid in tag_ids]
                predicted_spans[rec["doc_idx"]] = bio_to_spans(rec["offsets"], labels)

    return predicted_spans


def _resolve_device(device_arg):
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)
    if dev.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    return dev


def train_bilstm_crf_trial(
    train_records,
    val_records,
    val_frame,
    word2idx,
    char2idx,
    label2id,
    id2label,
    feature_cache,
    checkpoint_path,
    config,
    *,
    epochs=15,
    batch_size=32,
    max_tokens_per_batch=8192,
    patience=4,
    grad_clip=5.0,
    seed=42,
    device="auto",
    verbose=False,
):
    """Train a BiLSTM-CRF trial, checkpointing by validation micro F1."""
    _set_seed(seed)
    torch_device = _resolve_device(device)
    use_char = config["char_emb_dim"] > 0 and config["char_num_filters"] > 0
    use_ortho = bool(config["use_ortho"])

    model = BiLSTMCRF(
        vocab_size=len(word2idx),
        num_tags=len(label2id),
        char_vocab_size=len(char2idx) if use_char else 0,
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        char_emb_dim=config["char_emb_dim"],
        char_num_filters=config["char_num_filters"],
        char_kernel_sizes=config["char_kernel_sizes"],
        use_ortho=use_ortho,
        ortho_proj_dim=config["ortho_proj_dim"],
        dropout=config["dropout"],
        word_dropout=config["word_dropout"],
    ).to(torch_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    train_lengths = [len(rec["tokens"]) for rec in train_records]
    val_gold = list(val_frame["parsed_spans"])
    epoch_history = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_report = None
    best_val_preds = None
    epochs_without_improvement = 0
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    start_fit = monotonic()
    for epoch in range(1, epochs + 1):
        epoch_start = monotonic()
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for batch_indices in iter_bucketed_batches(
            train_lengths,
            max_batch_size=batch_size,
            max_tokens_per_batch=max_tokens_per_batch,
            shuffle=True,
            seed=seed + epoch,
        ):
            batch_recs = [train_records[i] for i in batch_indices]
            batch = _collate_prepared(
                batch_recs,
                word2idx,
                char2idx,
                feature_cache,
                include_tags=True,
                use_char=use_char,
                use_ortho=use_ortho,
            )
            word_ids = batch["word_ids"].to(torch_device)
            tags = batch["tags"].to(torch_device)
            mask = batch["mask"].to(torch_device)
            char_ids = batch["char_ids"].to(torch_device) if batch["char_ids"] is not None else None
            ortho_feats = batch["ortho_feats"].to(torch_device) if batch["ortho_feats"] is not None else None

            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(
                word_ids,
                tags,
                mask,
                char_ids=char_ids,
                ortho_feats=ortho_feats,
                reduction="token_mean",
            )
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_tokens = int(mask.sum().item())
            total_loss += float(loss.item()) * batch_tokens
            total_tokens += batch_tokens

        train_seconds = monotonic() - epoch_start
        train_loss = total_loss / max(total_tokens, 1)
        if verbose:
            print(f"  Epoch {epoch}/{epochs} train done ({train_seconds:.1f}s, loss={train_loss:.4f}); scoring validation...", flush=True)
        val_preds = _predict_prepared(
            model,
            val_records,
            len(val_frame),
            word2idx,
            char2idx,
            id2label,
            feature_cache,
            torch_device,
            batch_size=max(batch_size, 64),
            max_tokens_per_batch=max(max_tokens_per_batch, 16384),
        )
        val_report = _add_macro(evaluate_spans(val_gold, val_preds))
        val_f1 = val_report["micro"]["f1"]
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_f1)

        epoch_seconds = monotonic() - epoch_start
        epoch_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": current_lr,
            "validation_micro": val_report["micro"],
            "validation_macro_f1": val_report["macro_f1"],
            "seconds": epoch_seconds,
        })
        if verbose:
            print(
                f"  Epoch {epoch}/{epochs} | loss={train_loss:.4f} | "
                f"val_micro_f1={val_f1:.4f} | val_macro_f1={val_report['macro_f1']:.4f} | "
                f"lr={current_lr:.2e} | {epoch_seconds:.1f}s",
                flush=True,
            )

        if val_f1 > best_val_f1 or best_epoch == 0:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_report = val_report
            best_val_preds = val_preds
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                word2idx=word2idx,
                char2idx=char2idx,
                label2id=label2id,
                metadata={"best_epoch": epoch, "best_val_micro_f1": val_f1},
            )
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                if verbose:
                    print(f"  Early stopping after epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    fit_seconds = monotonic() - start_fit
    training_summary = {
        "training_documents": len(train_records),
        "trainable_parameters": param_count,
        "best_epoch": best_epoch,
        "epochs_ran": len(epoch_history),
        "epoch_history": epoch_history,
        "seconds": fit_seconds,
        "device": str(torch_device),
        "model_bytes": Path(checkpoint_path).stat().st_size,
    }
    return training_summary, best_val_report, best_val_preds


def _build_trial_configs(presets, overrides):
    if not presets:
        base = dict(PRESET_CONFIGS["bilstm_crf"])
        base.update({k: v for k, v in overrides.items() if v is not None})
        return {"bilstm_crf": base}
    configs = {}
    ablation_keys = {"char_emb_dim", "char_num_filters", "use_ortho", "ortho_proj_dim", "word_dropout"}
    for name in presets:
        if name not in PRESET_CONFIGS:
            raise ValueError(f"Unknown preset configuration: {name}")
        cfg = dict(PRESET_CONFIGS[name])
        for key, value in overrides.items():
            if value is None:
                continue
            if len(presets) > 1 and key in ablation_keys and not cfg[key]:
                continue
            cfg[key] = value
        configs[name] = cfg
    return configs


def develop(
    data_dir,
    run_dir,
    *,
    presets=("bilstm_crf",),
    config_overrides=None,
    epochs=15,
    batch_size=32,
    max_tokens_per_batch=8192,
    max_train_seq_len=384,
    patience=4,
    grad_clip=5.0,
    min_word_freq=2,
    max_vocab_size=None,
    max_train_groups=None,
    score_train=False,
    score_subgroups=True,
    seed=42,
    device="auto",
    verbose=False,
):
    """Train and compare BiLSTM-CRF configurations on the 80k/20k split."""
    if max_train_groups is not None and max_train_groups < 1:
        raise ValueError("Training group limit must be positive")
    if epochs < 1 or batch_size < 1 or max_tokens_per_batch < 1:
        raise ValueError("epochs, batch_size, and max_tokens_per_batch must be positive")

    data_dir = Path(data_dir)
    run_dir = Path(run_dir)
    trial_configs = _build_trial_configs(presets, config_overrides or {})

    if verbose:
        print("Loading the development source", flush=True)
    train_parquet = data_dir / "train.parquet"
    columns = _available_columns(train_parquet)
    source = load_partition(data_dir, "train", columns=columns)
    del source["spans"]
    train, validation, duplicates = development_split(source)
    del source
    gc.collect()

    if max_train_groups is not None:
        uids = train["uid"].drop_duplicates()
        keep = uids.sample(n=min(len(uids), max_train_groups), random_state=SPLIT_SEED)
        train = train.loc[train["uid"].isin(keep)].reset_index(drop=True)

    word2idx, _ = build_vocab(
        train["text"], min_freq=min_word_freq, max_vocab_size=max_vocab_size
    )
    label2id, id2label = build_label_mapping(train)

    if verbose:
        print(
            f"Preparing {len(train):,} fit and {len(validation):,} validation documents",
            flush=True,
        )
    train_records, observed_bio, skipped_empty = _prepare_dataset(
        train, word2idx, label2id=label2id, is_training=True
    )
    if len(observed_bio) < 2:
        raise ValueError("BiLSTM-CRF training requires at least two observed BIO labels")
    train_records = _chunk_training_records(train_records, label2id["O"], max_train_seq_len)
    val_records, _, _ = _prepare_dataset(validation, word2idx, is_training=False)
    char2idx = build_char_vocab((rec["tokens"] for rec in train_records), min_freq=1)
    feature_cache = _FeatureCache(char2idx)

    # Fresh output directory so runs never overwrite a frozen selection.
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "model_family": "BiLSTM-CRF",
        "split": {
            "seed": SPLIT_SEED,
            "validation_fraction": VALIDATION_FRACTION,
            "excluded_train_duplicate_text_rows": duplicates,
            "max_train_groups": max_train_groups,
        },
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in DEPENDENCIES},
            "cuda_available": torch.cuda.is_available(),
        },
        "train_source_sha256": _digest(train_parquet),
        "vocab": {
            "word_vocab_size": len(word2idx),
            "char_vocab_size": len(char2idx),
            "min_word_freq": min_word_freq,
            "max_vocab_size": max_vocab_size,
        },
        "training_label2id": label2id,
        "observed_bio_labels": sorted(observed_bio),
        "training_bio_counts": dict(observed_bio),
        "skipped_empty_training_docs": skipped_empty,
        "training_hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "max_tokens_per_batch": max_tokens_per_batch,
            "max_train_seq_len": max_train_seq_len,
            "patience": patience,
            "grad_clip": grad_clip,
            "seed": seed,
            "device": device,
        },
        "training_alignment": alignment_report(train),
        "validation_alignment": alignment_report(validation),
        "trials": {},
    }
    _write_json(run_dir / "configuration.json", report)
    if not score_train:
        del train
        gc.collect()

    val_token_lengths = [len(rec["tokens"]) for rec in val_records]

    for name, cfg in trial_configs.items():
        checkpoint_path = run_dir / f"{name}.pt"
        if verbose:
            print(f"Training {name}: {cfg}", flush=True)
        training, val_scores, val_preds = train_bilstm_crf_trial(
            train_records,
            val_records,
            validation,
            word2idx,
            char2idx,
            label2id,
            id2label,
            feature_cache,
            checkpoint_path,
            cfg,
            epochs=epochs,
            batch_size=batch_size,
            max_tokens_per_batch=max_tokens_per_batch,
            patience=patience,
            grad_clip=grad_clip,
            seed=seed,
            device=device,
            verbose=verbose,
        )
        trial = {
            "config": {**cfg, "char_kernel_sizes": list(cfg["char_kernel_sizes"])},
            "training": training,
            "validation": val_scores,
            "model_sha256": _digest(checkpoint_path),
        }

        if score_subgroups:
            trial["validation_subgroups"] = compute_subgroup_metrics(
                validation, val_preds, val_token_lengths
            )
        if score_train:
            predictor = BiLSTMCRFPredictor(checkpoint_path, device=_resolve_device(device))
            if verbose:
                print(f"Scoring {name} on training", flush=True)
            start_score = monotonic()
            train_preds = predictor.predict_spans_batch(
                train["text"],
                batch_size=max(batch_size, 64),
                max_tokens_per_batch=max(max_tokens_per_batch, 16384),
            )
            trial["training_scores"] = _add_macro(evaluate_spans(train["parsed_spans"], train_preds))
            trial["training_score_seconds"] = monotonic() - start_score
            _write_json(
                run_dir / f"{name}-training.json",
                {"scores": trial["training_scores"], "seconds": trial["training_score_seconds"]},
            )

        _write_json(run_dir / f"{name}.json", trial)
        report["trials"][name] = trial

    best = max(trial_configs, key=lambda key: report["trials"][key]["validation"]["micro"]["f1"])
    report["selected_config"] = best
    _write_json(run_dir / "validation.json", report)
    return report


def evaluate_held_out(
    data_dir,
    run_dir,
    *,
    batch_size=64,
    max_tokens_per_batch=16384,
    device="auto",
    score_subgroups=True,
):
    """Score only the frozen validation winner on the original held-out test set."""
    data_dir = Path(data_dir)
    run_dir = Path(run_dir)
    with (run_dir / "validation.json").open() as stream:
        development = json.load(stream)
    if development["split"]["max_train_groups"] is not None:
        raise ValueError("Use an unrestricted development run for final evaluation")
    destination = run_dir / "test.json"
    if destination.exists():
        raise FileExistsError("Held-out report already exists for this run")

    selected = development["selected_config"]
    if selected not in development["trials"]:
        raise ValueError("Unknown selected configuration")
    checkpoint_path = run_dir / f"{selected}.pt"
    trial = development["trials"][selected]
    if _digest(checkpoint_path) != trial["model_sha256"]:
        raise ValueError("Selected model changed since development")
    if _digest(data_dir / "train.parquet") != development["train_source_sha256"]:
        raise ValueError("Training source changed since development")

    test_parquet = data_dir / "test.parquet"
    source = load_partition(data_dir, "train", columns=("uid", "text"))
    test = load_partition(data_dir, "test", columns=_available_columns(test_parquet))
    shared_uids = _groups(source) & _groups(test)
    shared_text = set(source["text"]) & set(test["text"])
    if shared_uids or shared_text:
        raise ValueError(
            f"Held-out leakage: {len(shared_uids)} shared UIDs, "
            f"{len(shared_text)} shared exact texts"
        )
    del source

    alignment = alignment_report(test)
    predictor = BiLSTMCRFPredictor(checkpoint_path, device=_resolve_device(device))
    start = monotonic()
    predicted = predictor.predict_spans_batch(
        test["text"],
        batch_size=batch_size,
        max_tokens_per_batch=max_tokens_per_batch,
    )
    score_seconds = monotonic() - start
    scores = _add_macro(evaluate_spans(test["parsed_spans"], predicted))

    report = {
        "model_family": "BiLSTM-CRF",
        "selected_config": selected,
        "model_sha256": trial["model_sha256"],
        "test_source_sha256": _digest(test_parquet),
        "alignment": alignment,
        "scores": scores,
        "score_seconds": score_seconds,
        "device": str(predictor.device),
    }
    if score_subgroups:
        token_lengths = [len(tokenize_with_offsets(text)[0]) for text in test["text"]]
        report["subgroups"] = compute_subgroup_metrics(test, predicted, token_lengths)

    _write_json(destination, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    dev = stages.add_parser("develop")
    final = stages.add_parser("test")

    for stage in (dev, final):
        stage.add_argument("--data-dir", required=True, type=Path)
        stage.add_argument("--run-dir", required=True, type=Path)
        stage.add_argument("--device", default="auto")
        stage.add_argument("--no-subgroups", action="store_true")

    dev.add_argument(
        "--presets",
        nargs="+",
        choices=tuple(PRESET_CONFIGS),
        default=("bilstm_crf",),
    )
    dev.add_argument("--embedding-dim", type=int)
    dev.add_argument("--hidden-dim", type=int)
    dev.add_argument("--num-layers", type=int)
    dev.add_argument("--char-emb-dim", type=int)
    dev.add_argument("--char-num-filters", type=int)
    dev.add_argument("--no-char", action="store_true")
    dev.add_argument("--no-ortho", action="store_true")
    dev.add_argument("--dropout", type=float)
    dev.add_argument("--word-dropout", type=float)
    dev.add_argument("--lr", type=float)
    dev.add_argument("--weight-decay", type=float)
    dev.add_argument("--epochs", type=int, default=15)
    dev.add_argument("--batch-size", type=int, default=32)
    dev.add_argument("--max-tokens-per-batch", type=int, default=8192)
    dev.add_argument("--max-train-seq-len", type=int, default=384)
    dev.add_argument("--patience", type=int, default=4)
    dev.add_argument("--grad-clip", type=float, default=5.0)
    dev.add_argument("--min-word-freq", type=int, default=2)
    dev.add_argument("--max-vocab-size", type=int)
    dev.add_argument("--max-train-groups", type=int)
    dev.add_argument("--seed", type=int, default=42)
    dev.add_argument("--score-train", action="store_true")
    dev.add_argument("--verbose", action="store_true")

    final.add_argument("--batch-size", type=int, default=64)
    final.add_argument("--max-tokens-per-batch", type=int, default=16384)

    args = parser.parse_args()
    if args.stage == "develop":
        overrides = {
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "char_emb_dim": 0 if args.no_char else args.char_emb_dim,
            "char_num_filters": 0 if args.no_char else args.char_num_filters,
            "use_ortho": False if args.no_ortho else None,
            "dropout": args.dropout,
            "word_dropout": args.word_dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        }
        report = develop(
            args.data_dir,
            args.run_dir,
            presets=args.presets,
            config_overrides=overrides,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_tokens_per_batch=args.max_tokens_per_batch,
            max_train_seq_len=args.max_train_seq_len,
            patience=args.patience,
            grad_clip=args.grad_clip,
            min_word_freq=args.min_word_freq,
            max_vocab_size=args.max_vocab_size,
            max_train_groups=args.max_train_groups,
            score_train=args.score_train,
            score_subgroups=not args.no_subgroups,
            seed=args.seed,
            device=args.device,
            verbose=args.verbose,
        )
        selected = report["selected_config"]
        print(f"Selected {selected} on validation")
        print(report["trials"][selected]["validation"]["micro"])
    else:
        report = evaluate_held_out(
            args.data_dir,
            args.run_dir,
            batch_size=args.batch_size,
            max_tokens_per_batch=args.max_tokens_per_batch,
            device=args.device,
            score_subgroups=not args.no_subgroups,
        )
        print(f"Held-out scores for {report['selected_config']}")
        print(report["scores"]["micro"])


if __name__ == "__main__":
    main()
