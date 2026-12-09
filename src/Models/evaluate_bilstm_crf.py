"""
Evaluation script to load a trained BiLSTM-CRF model and evaluate on validation/test data.
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.Preprocessing.data_loader import load_data
from src.Preprocessing.Splitting import split_train_validation
from src.Preprocessing.label_mapping import decode_bio_labels
from src.Dataset.bilstm_dataset import PIIDataset, pad_collate_fn
from src.Models.bilstm_crf import BiLSTM_CRF
from src.Evaluation.entity_metrics import (
    evaluate_entity_predictions,
    format_classification_report
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BiLSTM-CRF on validation or test data")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--model_path", type=str, default="models/bilstm_crf/best_bilstm_crf.pt", help="Path to checkpoint")
    parser.add_argument("--model_dir", type=str, default="models/bilstm_crf", help="Directory with word2idx.json & label2id.json")
    parser.add_argument("--eval_set", type=str, default="val", choices=["val", "test"], help="Dataset to evaluate ('val' or 'test')")
    parser.add_argument("--sample_size", type=int, default=None, help="Optional sample size")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--max_len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu or cuda)")
    parser.add_argument("--output_file", type=str, default=None, help="Path to save report text")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading vocabulary and label mapping from {args.model_dir}...")
    with open(os.path.join(args.model_dir, "word2idx.json"), "r", encoding="utf-8") as f:
        word2idx = json.load(f)

    with open(os.path.join(args.model_dir, "label2id.json"), "r", encoding="utf-8") as f:
        label2id = json.load(f)

    id2label = {int(idx): label for label, idx in label2id.items()}

    print(f"Loading checkpoint from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)

    model = BiLSTM_CRF(
        vocab_size=checkpoint.get("vocab_size", len(word2idx)),
        num_tags=checkpoint.get("num_tags", len(label2id)),
        embedding_dim=checkpoint.get("embedding_dim", 128),
        hidden_dim=checkpoint.get("hidden_dim", 256),
        pad_idx=word2idx.get("<PAD>", 0)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Loading {args.eval_set} data...")
    train_df, test_df = load_data(args.data_dir)

    if args.eval_set == "val":
        _, eval_df = split_train_validation(train_df, test_size=0.20, random_state=42, group_column="uid")
    else:
        eval_df = test_df

    if args.sample_size is not None and args.sample_size < len(eval_df):
        eval_df = eval_df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    print(f"Evaluating on {len(eval_df):,} records...")
    eval_dataset = PIIDataset(eval_df, word2idx=word2idx, label2id=label2id, max_len=args.max_len)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate_fn)

    gold_labels_all = []
    pred_labels_all = []
    domains_all = []

    with torch.no_grad():
        for batch in eval_loader:
            token_ids = batch["token_ids"].to(device)
            mask = batch["mask"].to(device)
            pred_paths = model.decode(token_ids, mask=mask)

            for b, pred_path in enumerate(pred_paths):
                seq_len = batch["lengths"][b].item()
                gold_seq = batch["labels"][b][:seq_len]
                pred_seq = decode_bio_labels(pred_path, id2label)

                gold_labels_all.append(gold_seq)
                pred_labels_all.append(pred_seq)
                domains_all.append(batch["domains"][b])

    metrics = evaluate_entity_predictions(gold_labels_all, pred_labels_all, domains=domains_all)
    report = format_classification_report(metrics)
    print("\n" + report)

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report saved to {args.output_file}")


if __name__ == "__main__":
    main()
