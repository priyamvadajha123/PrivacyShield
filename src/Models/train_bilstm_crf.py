"""
Main execution script to train and evaluate the BiLSTM-CRF model for PII Detection.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.Preprocessing.data_loader import load_data
from src.Preprocessing.Splitting import split_train_validation
from src.Preprocessing.label_mapping import build_label_mapping
from src.Preprocessing.word_preprocessing import build_vocab
from src.Dataset.bilstm_dataset import PIIDataset, pad_collate_fn, BucketBatchSampler
from src.Models.bilstm_crf import BiLSTM_CRF
from src.train_bilstm import BiLSTMTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train BiLSTM-CRF for PII Detection")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory")
    parser.add_argument("--output_dir", type=str, default="models/bilstm_crf", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=None, help="Optional sample size for training")
    parser.add_argument("--val_sample_size", type=int, default=None, help="Optional sample size for validation")
    parser.add_argument("--min_freq", type=int, default=2, help="Minimum word frequency for vocab")
    parser.add_argument("--max_vocab_size", type=int, default=50000, help="Maximum vocab size")
    parser.add_argument("--embedding_dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=256, help="BiLSTM hidden dimension")
    parser.add_argument("--num_layers", type=int, default=1, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.33, help="Dropout rate")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.002, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--max_len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu or cuda)")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    print("=" * 60)
    print("BiLSTM-CRF PII Extraction Pipeline")
    print("=" * 60)

    # 1. Load Data
    print(f"Loading data from {args.data_dir}...")
    train_df, test_df = load_data(args.data_dir)
    print(f"Loaded train: {len(train_df):,} records, test: {len(test_df):,} records")

    # 2. Split Train/Validation by UID
    print("Performing UID-based 80/20 train/validation split (seed=42)...")
    train_split_df, val_split_df = split_train_validation(
        train_df,
        test_size=0.20,
        random_state=42,
        group_column="uid"
    )
    print(f"Train split size: {len(train_split_df):,} | Val split size: {len(val_split_df):,}")

    # 3. Build Label Mapping & Vocabulary from full train split
    print("Building full BIO label mapping from training split...")
    label2id, id2label = build_label_mapping(train_split_df)
    print(f"Total BIO labels: {len(label2id)} (including 'O')")

    if args.sample_size is not None and args.sample_size < len(train_split_df):
        print(f"Subsampling training set to {args.sample_size:,} records...")
        train_split_subset = train_split_df.sample(n=args.sample_size, random_state=args.seed).reset_index(drop=True)
    else:
        train_split_subset = train_split_df

    if args.val_sample_size is not None and args.val_sample_size < len(val_split_df):
        print(f"Subsampling validation set to {args.val_sample_size:,} records...")
        val_split_subset = val_split_df.sample(n=args.val_sample_size, random_state=args.seed).reset_index(drop=True)
    else:
        val_split_subset = val_split_df

    print(f"Building vocabulary (min_freq={args.min_freq}, max_vocab_size={args.max_vocab_size})...")
    word2idx, idx2word = build_vocab(
        train_split_subset["text"],
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size
    )
    print(f"Vocabulary size: {len(word2idx):,} words")

    # 4. Prepare Datasets and DataLoaders
    print("Creating PyTorch datasets...")
    train_dataset = PIIDataset(
        train_split_subset,
        word2idx=word2idx,
        label2id=label2id,
        max_len=args.max_len
    )
    val_dataset = PIIDataset(
        val_split_subset,
        word2idx=word2idx,
        label2id=label2id,
        max_len=args.max_len
    )

    train_sampler = BucketBatchSampler(
        [s["length"] for s in train_dataset.samples],
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed
    )
    val_sampler = BucketBatchSampler(
        [s["length"] for s in val_dataset.samples],
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=pad_collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=pad_collate_fn
    )

    # 5. Initialize Model
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing BiLSTM-CRF model on {device}...")
    model = BiLSTM_CRF(
        vocab_size=len(word2idx),
        num_tags=len(label2id),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_idx=word2idx["<PAD>"]
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    # 6. Train & Evaluate
    trainer = BiLSTMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        id2label=id2label,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        output_dir=args.output_dir
    )

    results = trainer.fit(
        epochs=args.epochs,
        word2idx=word2idx,
        label2id=label2id
    )

    print("\nTraining completed successfully!")
    print(f"Best Validation Micro-F1: {results['best_val_f1']:.4f}")
    print(f"Artifacts saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
