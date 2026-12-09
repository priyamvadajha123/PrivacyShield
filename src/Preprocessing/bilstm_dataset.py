"""
Dataset and DataLoader utilities for BiLSTM-CRF PII extraction.
"""

import random
import torch
from torch.utils.data import Dataset, Sampler
from typing import List, Dict, Any, Optional, Iterator

from src.Preprocessing.word_preprocessing import (
    align_word_bio,
    tokenize_with_offsets,
    PAD_TOKEN,
    UNK_TOKEN
)
from src.Preprocessing.label_mapping import encode_bio_labels


class PIIDataset(Dataset):
    """
    PyTorch Dataset for PII token sequences.
    """

    def __init__(
        self,
        df,
        word2idx: Dict[str, int],
        label2id: Dict[str, int],
        max_len: Optional[int] = None,
        is_test: bool = False
    ):
        """
        Args:
            df: DataFrame containing at least 'text' (and 'parsed_spans' if not is_test).
            word2idx: Vocabulary mapping lowercase tokens to integer IDs.
            label2id: Mapping from BIO label strings to integer IDs.
            max_len: Optional maximum token sequence length (longer sequences truncated).
            is_test: If True, do not look for 'parsed_spans'.
        """
        self.word2idx = word2idx
        self.label2id = label2id
        self.max_len = max_len
        self.is_test = is_test

        self.samples = []
        self._prepare_samples(df)

    def _prepare_samples(self, df):
        unk_idx = self.word2idx.get(UNK_TOKEN, 1)
        texts = df["text"].tolist()
        uids = df["uid"].tolist() if "uid" in df.columns else [""] * len(texts)
        domains = df["domain"].tolist() if "domain" in df.columns else [""] * len(texts)
        has_spans = (not self.is_test) and ("parsed_spans" in df.columns)
        spans_list = df["parsed_spans"].tolist() if has_spans else [None] * len(texts)

        for text, uid, domain, parsed_spans in zip(texts, uids, domains, spans_list):
            if self.is_test or parsed_spans is None:
                tokens, _ = tokenize_with_offsets(text)
                labels = ["O"] * len(tokens)
            else:
                tokens, labels, _ = align_word_bio(text, parsed_spans)

            if self.max_len is not None and len(tokens) > self.max_len:
                tokens = tokens[:self.max_len]
                labels = labels[:self.max_len]

            # Convert tokens to IDs using lowercase lookup (consistent with build_vocab)
            token_ids = [self.word2idx.get(t.lower(), unk_idx) for t in tokens]
            # Safely encode BIO labels, defaulting to 'O' (ID 0) if an unknown label occurs
            label_ids = [self.label2id.get(lbl, 0) for lbl in labels]

            self.samples.append({
                "uid": uid,
                "domain": domain,
                "tokens": tokens,
                "token_ids": token_ids,
                "labels": labels,
                "label_ids": label_ids,
                "length": len(tokens)
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def pad_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
    pad_label_id: int = 0
) -> Dict[str, Any]:
    """
    Collate function to dynamically pad token and label sequences in a batch.

    Args:
        batch: List of sample dicts from PIIDataset.
        pad_token_id: Integer ID for <PAD> token.
        pad_label_id: Integer ID for padding label (defaults to 0, which is 'O').

    Returns:
        dict containing:
            token_ids: LongTensor of shape (batch_size, max_seq_len)
            mask: BoolTensor of shape (batch_size, max_seq_len)
            label_ids: LongTensor of shape (batch_size, max_seq_len)
            lengths: LongTensor of shape (batch_size,)
            tokens: List[List[str]] original tokens
            labels: List[List[str]] original BIO label strings
            uids: List[str]
            domains: List[str]
    """
    batch_size = len(batch)
    lengths = [sample["length"] for sample in batch]
    max_len = max(lengths) if lengths else 0

    token_ids_tensor = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    mask_tensor = torch.zeros((batch_size, max_len), dtype=torch.bool)
    label_ids_tensor = torch.full((batch_size, max_len), pad_label_id, dtype=torch.long)

    tokens_list = []
    labels_list = []
    uids_list = []
    domains_list = []

    for i, sample in enumerate(batch):
        seq_len = sample["length"]
        if seq_len > 0:
            token_ids_tensor[i, :seq_len] = torch.tensor(sample["token_ids"], dtype=torch.long)
            mask_tensor[i, :seq_len] = True
            label_ids_tensor[i, :seq_len] = torch.tensor(sample["label_ids"], dtype=torch.long)

        tokens_list.append(sample["tokens"])
        labels_list.append(sample["labels"])
        uids_list.append(sample["uid"])
        domains_list.append(sample["domain"])

    return {
        "token_ids": token_ids_tensor,
        "mask": mask_tensor,
        "label_ids": label_ids_tensor,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "tokens": tokens_list,
        "labels": labels_list,
        "uids": uids_list,
        "domains": domains_list
    }


class BucketBatchSampler(Sampler[List[int]]):
    """
    Length-bucketed batch sampler to reduce padding overhead while preserving batch randomness.
    """

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        shuffle: bool = True,
        pool_multiplier: int = 32,
        seed: int = 42
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool_size = batch_size * pool_multiplier
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[List[int]]:
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            self.rng.shuffle(indices)

        batches = []
        for pool_start in range(0, len(indices), self.pool_size):
            pool = indices[pool_start:pool_start + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start:b_start + self.batch_size])

        if self.shuffle:
            self.rng.shuffle(batches)

        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
