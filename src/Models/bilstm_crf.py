"""
BiLSTM-CRF Neural Architecture for Named Entity Recognition / PII Detection.
"""

import json
from pathlib import Path
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict, Any

from src.Models.crf import CRF
from src.Preprocessing.word_preprocessing import tokenize_with_offsets, PAD_TOKEN, UNK_TOKEN
from src.Preprocessing.label_mapping import decode_bio_labels
from src.Evaluation.entity_metrics import bio_to_spans


class BiLSTM_CRF(nn.Module):
    """
    Bidirectional LSTM with Conditional Random Field (CRF) sequence tagger.

    Args:
        vocab_size (int): Size of input vocabulary.
        num_tags (int): Number of target BIO tags.
        embedding_dim (int): Word embedding dimension.
        hidden_dim (int): LSTM hidden dimension (split evenly across directions).
        num_layers (int): Number of stacked BiLSTM layers.
        dropout (float): Dropout probability.
        pad_idx (int): Vocabulary index used for padding tokens.
    """

    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.33,
        pad_idx: int = 0
    ):
        super(BiLSTM_CRF, self).__init__()

        self.vocab_size = vocab_size
        self.num_tags = num_tags
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        # Word Embedding Layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )

        self.dropout = nn.Dropout(dropout)

        # Bidirectional LSTM
        # hidden_dim // 2 for each direction so total output dim is hidden_dim
        lstm_hidden = hidden_dim // 2
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Linear projection to emission scores (num_tags)
        self.fc = nn.Linear(hidden_dim, num_tags)

        # CRF sequence labeling layer
        self.crf = CRF(num_tags)

    def forward(
        self,
        token_ids: torch.Tensor,
        tags: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        If `tags` is provided, returns NLL loss.
        If `tags` is None, returns emission logits of shape (batch_size, seq_len, num_tags).
        """
        if mask is None:
            mask = (token_ids != self.pad_idx)

        emissions = self.get_emissions(token_ids)

        if tags is not None:
            loss = self.crf(emissions, tags, mask=mask)
            return loss

        return emissions

    def get_emissions(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Compute emissions from token IDs through Embedding -> BiLSTM -> Linear.
        """
        # (batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        embeds = self.dropout(self.embedding(token_ids))

        # (batch_size, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)

        # (batch_size, seq_len, num_tags)
        emissions = self.fc(lstm_out)
        return emissions

    def decode(
        self,
        token_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> List[List[int]]:
        """
        Decode the most likely sequence of tag IDs using Viterbi decoding.

        Args:
            token_ids: (batch_size, seq_len)
            mask: Optional (batch_size, seq_len) boolean mask

        Returns:
            List of decoded tag ID sequences.
        """
        if mask is None:
            mask = (token_ids != self.pad_idx)

        emissions = self.get_emissions(token_ids)
        return self.crf.decode(emissions, mask=mask)


class BiLSTMPredictor:
    """
    Inference wrapper for a trained BiLSTM-CRF model that predicts character-level PII spans.
    """

    def __init__(
        self,
        model: BiLSTM_CRF,
        word2idx: Dict[str, int],
        id2label: Dict[int, str],
        device: Optional[torch.device] = None
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.word2idx = word2idx
        self.id2label = id2label
        self.pad_idx = word2idx.get(PAD_TOKEN, 0)
        self.unk_idx = word2idx.get(UNK_TOKEN, 1)

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str | Path,
        checkpoint_name: str = "best_bilstm_crf.pt",
        device: Optional[torch.device] = None
    ) -> "BiLSTMPredictor":
        """
        Load a BiLSTMPredictor from a saved model directory containing
        `word2idx.json`, `label2id.json`, and the model checkpoint.
        """
        model_dir = Path(model_dir)
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(model_dir / "word2idx.json", "r", encoding="utf-8") as f:
            word2idx = json.load(f)
        with open(model_dir / "label2id.json", "r", encoding="utf-8") as f:
            label2id = json.load(f)

        id2label = {int(idx): label for label, idx in label2id.items()}
        checkpoint = torch.load(model_dir / checkpoint_name, map_location=device, weights_only=False)

        model = BiLSTM_CRF(
            vocab_size=checkpoint.get("vocab_size", len(word2idx)),
            num_tags=checkpoint.get("num_tags", len(label2id)),
            embedding_dim=checkpoint.get("embedding_dim", 128),
            hidden_dim=checkpoint.get("hidden_dim", 256),
            num_layers=checkpoint.get("num_layers", 1),
            pad_idx=word2idx.get(PAD_TOKEN, 0)
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        return cls(model=model, word2idx=word2idx, id2label=id2label, device=device)

    def predict_spans(self, text: str, max_len: Optional[int] = None) -> List[Dict[str, Any]]:
        """Predict character-level PII spans for a single document."""
        return self.predict_spans_batch([text], batch_size=1, max_len=max_len)[0]

    @torch.no_grad()
    def predict_spans_batch(
        self,
        texts: List[str],
        batch_size: int = 256,
        max_len: Optional[int] = None
    ) -> List[List[Dict[str, Any]]]:
        """
        Predict character-level PII spans for a list of documents using length-sorted batching.
        """
        self.model.eval()
        n_docs = len(texts)
        if n_docs == 0:
            return []

        tokenized = []
        for idx, text in enumerate(texts):
            tokens, offsets = tokenize_with_offsets(text)
            if max_len is not None and len(tokens) > max_len:
                tokens = tokens[:max_len]
                offsets = offsets[:max_len]
            token_ids = [self.word2idx.get(t.lower(), self.unk_idx) for t in tokens]
            tokenized.append((idx, offsets, token_ids))

        # Sort by sequence length to minimize padding during inference
        non_empty = [item for item in tokenized if len(item[2]) > 0]
        non_empty.sort(key=lambda x: len(x[2]))

        results: List[List[Dict[str, Any]]] = [[] for _ in range(n_docs)]

        for start in range(0, len(non_empty), batch_size):
            chunk = non_empty[start:start + batch_size]
            max_seq_len = max(len(item[2]) for item in chunk)

            batch_ids = torch.full((len(chunk), max_seq_len), self.pad_idx, dtype=torch.long)
            batch_mask = torch.zeros((len(chunk), max_seq_len), dtype=torch.bool)

            for b_idx, (_, _, tids) in enumerate(chunk):
                seq_l = len(tids)
                batch_ids[b_idx, :seq_l] = torch.tensor(tids, dtype=torch.long)
                batch_mask[b_idx, :seq_l] = True

            batch_ids = batch_ids.to(self.device)
            batch_mask = batch_mask.to(self.device)

            pred_paths = self.model.decode(batch_ids, mask=batch_mask)

            for (orig_idx, offsets, _), pred_path in zip(chunk, pred_paths):
                pred_bio = decode_bio_labels(pred_path, self.id2label)
                results[orig_idx] = bio_to_spans(pred_bio, offsets)

        return results
