"""PyTorch BiLSTM-CRF sequence tagger and predictor for PII span detection."""

from collections import Counter
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.Preprocessing.word_preprocessing import UNK_TOKEN, tokenize_with_offsets
from src.evaluation import bio_to_spans

CHAR_PAD_TOKEN = "<CPAD>"
CHAR_UNK_TOKEN = "<CUNK>"
CHAR_BOW_TOKEN = "<BOW>"
CHAR_EOW_TOKEN = "<EOW>"
DEFAULT_MAX_CHAR_LEN = 16
ORTHO_DIM = 12


def build_char_vocab(token_sequences, min_freq=1):
    """Build a cased character vocabulary from training token sequences."""
    char_freq = Counter()
    for tokens in token_sequences:
        for token in tokens:
            char_freq.update(token)

    char2idx = {
        CHAR_PAD_TOKEN: 0,
        CHAR_UNK_TOKEN: 1,
        CHAR_BOW_TOKEN: 2,
        CHAR_EOW_TOKEN: 3,
    }
    for ch, count in char_freq.most_common():
        if count >= min_freq and ch not in char2idx:
            char2idx[ch] = len(char2idx)
    return char2idx


def encode_token_chars(token, char2idx, max_char_len=DEFAULT_MAX_CHAR_LEN):
    """Encode one token into cased character IDs bounded by max_char_len."""
    if len(token) > max_char_len:
        half = max_char_len // 2
        clipped = token[:half] + token[-(max_char_len - half):]
    else:
        clipped = token
    unk_id = char2idx[CHAR_UNK_TOKEN]
    bow_id = char2idx[CHAR_BOW_TOKEN]
    eow_id = char2idx[CHAR_EOW_TOKEN]
    return [bow_id] + [char2idx.get(ch, unk_id) for ch in clipped] + [eow_id]


def token_orthographic_features(tokens):
    """Extract fixed-width orthographic and shape features for a token list."""
    if not tokens:
        return np.zeros((0, ORTHO_DIM), dtype=np.float32)
    rows = np.zeros((len(tokens), ORTHO_DIM), dtype=np.float32)
    for i, token in enumerate(tokens):
        length = len(token)
        digits = sum(ch.isdigit() for ch in token)
        has_alpha = any(ch.isalpha() for ch in token)
        rows[i, 0] = 1.0 if token.isupper() else 0.0
        rows[i, 1] = 1.0 if token.islower() else 0.0
        rows[i, 2] = 1.0 if token.istitle() else 0.0
        rows[i, 3] = 1.0 if token.isdigit() else 0.0
        rows[i, 4] = 1.0 if digits > 0 else 0.0
        rows[i, 5] = 1.0 if has_alpha else 0.0
        rows[i, 6] = 1.0 if token.isalnum() else 0.0
        rows[i, 7] = 1.0 if (length == 1 and not token.isalnum() and not token.isspace()) else 0.0
        rows[i, 8] = 1.0 if "_" in token else 0.0
        rows[i, 9] = 1.0 if token.isascii() else 0.0
        rows[i, 10] = digits / length
        rows[i, 11] = min(length, 30) / 30.0
    return rows


def collate_batch(examples, word2idx, char2idx, *, label2id=None, max_char_len=DEFAULT_MAX_CHAR_LEN,
                  use_char=True, use_ortho=True):
    """Pad variable-length document token, character, ortho, and tag tensors."""
    batch_size = len(examples)
    max_seq_len = max(len(ex["tokens"]) for ex in examples)
    unk_word_id = word2idx[UNK_TOKEN]

    word_ids = torch.zeros((batch_size, max_seq_len), dtype=torch.long)
    mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool)
    tags = torch.zeros((batch_size, max_seq_len), dtype=torch.long) if label2id is not None else None
    ortho_feats = (
        torch.zeros((batch_size, max_seq_len, ORTHO_DIM), dtype=torch.float32)
        if use_ortho else None
    )

    encoded_chars = [] if use_char else None
    max_token_chars = 4

    for b, ex in enumerate(examples):
        tokens = ex["tokens"]
        seq_len = len(tokens)
        mask[b, :seq_len] = True
        w_ids = ex.get("word_ids")
        if w_ids is None:
            w_ids = [word2idx.get(tok.lower(), unk_word_id) for tok in tokens]
        word_ids[b, :seq_len] = torch.tensor(w_ids, dtype=torch.long)

        if use_ortho:
            ortho_np = ex.get("ortho")
            if ortho_np is None:
                ortho_np = token_orthographic_features(tokens)
            ortho_feats[b, :seq_len] = torch.from_numpy(ortho_np)

        if use_char:
            c_seqs = ex.get("char_ids")
            if c_seqs is None:
                c_seqs = [encode_token_chars(tok, char2idx, max_char_len=max_char_len) for tok in tokens]
            encoded_chars.append(c_seqs)
            for seq in c_seqs:
                if len(seq) > max_token_chars:
                    max_token_chars = len(seq)

        if tags is not None:
            t_ids = ex.get("tag_ids")
            if t_ids is None:
                t_ids = [label2id[label] for label in ex["labels"]]
            tags[b, :seq_len] = torch.tensor(t_ids, dtype=torch.long)

    char_ids = None
    if use_char:
        char_ids = torch.zeros((batch_size, max_seq_len, max_token_chars), dtype=torch.long)
        for b, c_seqs in enumerate(encoded_chars):
            for t, seq in enumerate(c_seqs):
                char_ids[b, t, :len(seq)] = torch.tensor(seq, dtype=torch.long)

    return {
        "word_ids": word_ids,
        "char_ids": char_ids,
        "ortho_feats": ortho_feats,
        "mask": mask,
        "tags": tags,
    }


class CharCNNEncoder(nn.Module):
    """Multi-width 1D CNN over cased token characters with max-over-time pooling."""

    def __init__(self, char_vocab_size, char_emb_dim=30, num_filters=30,
                 kernel_sizes=(2, 3, 4), dropout=0.25):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.min_char_len = max(self.kernel_sizes)
        self.out_dim = num_filters * len(self.kernel_sizes)
        self.embedding = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList([
            nn.Conv1d(char_emb_dim, num_filters, kernel_size=k)
            for k in self.kernel_sizes
        ])

    def forward(self, char_ids, mask):
        batch_size, seq_len, char_len = char_ids.shape
        out = char_ids.new_zeros((batch_size, seq_len, self.out_dim), dtype=self.embedding.weight.dtype)
        active = char_ids[mask]
        if active.numel() == 0:
            return out
        if char_len < self.min_char_len:
            pad = active.new_zeros((active.size(0), self.min_char_len - char_len))
            active = torch.cat([active, pad], dim=1)
        emb = self.dropout(self.embedding(active)).transpose(1, 2)
        pooled = [torch.relu(conv(emb)).amax(dim=-1) for conv in self.convs]
        out[mask] = torch.cat(pooled, dim=-1)
        return out


class _LinearChainCRFFunction(torch.autograd.Function):
    """Memory-efficient forward-backward autograd function for LinearChainCRF."""

    @staticmethod
    def forward(ctx, emissions, tags, mask, start_t, end_t, trans):
        batch_size, seq_len, num_tags = emissions.shape
        alphas = emissions.new_empty((seq_len, batch_size, num_tags))
        alpha = start_t.unsqueeze(0) + emissions[:, 0]
        alphas[0] = alpha
        trans_unsq = trans.unsqueeze(0)

        for t in range(1, seq_len):
            next_alpha = torch.logsumexp(alpha.unsqueeze(2) + trans_unsq, dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)
            alphas[t] = alpha

        log_z = torch.logsumexp(alpha + end_t.unsqueeze(0), dim=1)

        score = start_t[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(1)
        for t in range(1, seq_len):
            step_mask = mask[:, t].to(emissions.dtype)
            trans_score = trans[tags[:, t - 1], tags[:, t]]
            emit_score = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + (trans_score + emit_score) * step_mask

        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        score = score + end_t[last_tags]

        ctx.save_for_backward(emissions, tags, mask, start_t, end_t, trans, alphas, log_z, last_idx)
        return log_z - score

    @staticmethod
    def backward(ctx, grad_out):
        emissions, tags, mask, start_t, end_t, trans, alphas, log_z, last_idx = ctx.saved_tensors
        batch_size, seq_len, num_tags = emissions.shape
        dtype = emissions.dtype

        betas = emissions.new_empty((seq_len, batch_size, num_tags))
        end_expanded = end_t.unsqueeze(0).expand(batch_size, num_tags)
        betas[seq_len - 1] = end_expanded
        trans_unsq = trans.unsqueeze(0)

        for t in range(seq_len - 2, -1, -1):
            next_score = (betas[t + 1] + emissions[:, t + 1]).unsqueeze(1)
            prev_beta = torch.logsumexp(next_score + trans_unsq, dim=2)
            betas[t] = torch.where(mask[:, t + 1].unsqueeze(1), prev_beta, end_expanded)

        node_marg = torch.exp(alphas + betas - log_z.view(1, batch_size, 1)).transpose(0, 1)
        mask_f = mask.to(dtype)
        node_marg = node_marg * mask_f.unsqueeze(2)

        d_emit = node_marg.clone()
        d_emit.scatter_add_(2, tags.unsqueeze(2), -mask_f.unsqueeze(2))
        d_emit = d_emit * grad_out.view(batch_size, 1, 1)

        g_col = grad_out.unsqueeze(1)
        d_start = (node_marg[:, 0] * g_col).sum(dim=0)
        d_start.index_add_(0, tags[:, 0], -grad_out)

        p_end = node_marg.gather(1, last_idx.view(batch_size, 1, 1).expand(batch_size, 1, num_tags)).squeeze(1)
        d_end = (p_end * g_col).sum(dim=0)
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        d_end.index_add_(0, last_tags, -grad_out)

        d_trans = torch.zeros_like(trans)
        if seq_len > 1:
            a_max = alphas[:-1].amax(dim=2, keepdim=True)
            b_raw = emissions[:, 1:].transpose(0, 1) + betas[1:]
            b_max = b_raw.amax(dim=2, keepdim=True)
            tr_max = trans.max()
            log_scale = a_max + b_max + tr_max - log_z.view(1, batch_size, 1)
            if bool((log_scale < 80.0).all().item()):
                step_w = mask_f[:, 1:].t() * grad_out.unsqueeze(0)
                scale = torch.exp(log_scale) * step_w.unsqueeze(2)
                a_mat = torch.exp(alphas[:-1] - a_max).reshape(-1, num_tags)
                b_mat = (torch.exp(b_raw - b_max) * scale).reshape(-1, num_tags)
                d_trans = torch.exp(trans - tr_max) * (a_mat.t() @ b_mat)
                flat_idx = (tags[:, :-1] * num_tags + tags[:, 1:]).reshape(-1)
                w_flat = (mask_f[:, 1:] * grad_out.unsqueeze(1)).reshape(-1)
                d_trans.view(-1).index_add_(0, flat_idx, -w_flat)
            else:
                log_z_view = log_z.view(batch_size, 1, 1)
                for t in range(1, seq_len):
                    g_step = mask_f[:, t] * grad_out
                    edge_log = (
                        alphas[t - 1].unsqueeze(2)
                        + trans_unsq
                        + (emissions[:, t] + betas[t]).unsqueeze(1)
                        - log_z_view
                    )
                    d_trans = d_trans + (torch.exp(edge_log) * g_step.view(batch_size, 1, 1)).sum(dim=0)
                    d_trans.index_put_((tags[:, t - 1], tags[:, t]), -g_step, accumulate=True)

        return d_emit, None, None, d_start, d_end, d_trans


class LinearChainCRF(nn.Module):
    """Linear-chain CRF with exact forward log-partition and Viterbi decoding."""

    def __init__(self, num_tags):
        super().__init__()
        if num_tags < 1:
            raise ValueError("num_tags must be positive")
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _validate(self, emissions, mask, tags=None):
        if emissions.dim() != 3:
            raise ValueError("emissions must have shape (batch, seq_len, num_tags)")
        if emissions.size(2) != self.num_tags:
            raise ValueError(f"Expected {self.num_tags} tags, got {emissions.size(2)}")
        if mask.shape != emissions.shape[:2]:
            raise ValueError("mask shape must match emissions[:2]")
        if not mask[:, 0].all():
            raise ValueError("Every sequence in a batch must have mask[:, 0] == True")
        if tags is not None and tags.shape != emissions.shape[:2]:
            raise ValueError("tags shape must match emissions[:2]")

    def forward(self, emissions, tags, mask, reduction="mean"):
        """Compute exact negative log-likelihood for the given tag sequences."""
        self._validate(emissions, mask, tags)
        nll = _LinearChainCRFFunction.apply(
            emissions, tags, mask, self.start_transitions, self.end_transitions, self.transitions
        )
        if reduction == "none":
            return nll
        if reduction == "sum":
            return nll.sum()
        if reduction == "mean":
            return nll.mean()
        if reduction == "token_mean":
            return nll.sum() / mask.sum().clamp(min=1)
        raise ValueError(f"Unsupported reduction: {reduction}")

    def decode(self, emissions, mask):
        """Return the highest-scoring tag sequence per document via Viterbi."""
        self._validate(emissions, mask)
        batch_size, seq_len, _ = emissions.shape
        viterbi = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        trans = self.transitions.unsqueeze(0)
        history = []

        for t in range(1, seq_len):
            scores = viterbi.unsqueeze(2) + trans
            best_scores, best_prev = scores.max(dim=1)
            best_scores = best_scores + emissions[:, t]
            viterbi = torch.where(mask[:, t].unsqueeze(1), best_scores, viterbi)
            history.append(best_prev)

        viterbi = viterbi + self.end_transitions.unsqueeze(0)
        lengths = mask.long().sum(dim=1).tolist()
        best_last_tags = viterbi.argmax(dim=1).tolist()

        best_paths = []
        for b in range(batch_size):
            seq_l = lengths[b]
            tag = best_last_tags[b]
            path = [tag]
            for t in range(seq_l - 2, -1, -1):
                tag = int(history[t][b, tag].item())
                path.append(tag)
            path.reverse()
            best_paths.append(path)
        return best_paths


class BiLSTMCRF(nn.Module):
    """Jointly trained Word + CharCNN + Orthographic BiLSTM-CRF tagger."""

    def __init__(
        self,
        vocab_size,
        num_tags,
        *,
        char_vocab_size=0,
        embedding_dim=100,
        hidden_dim=256,
        num_layers=2,
        char_emb_dim=30,
        char_num_filters=30,
        char_kernel_sizes=(2, 3, 4),
        use_ortho=True,
        ortho_proj_dim=16,
        dropout=0.35,
        word_dropout=0.05,
    ):
        super().__init__()
        if hidden_dim < 2 or hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be a positive even integer")
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not (0.0 <= dropout < 1.0) or not (0.0 <= word_dropout < 1.0):
            raise ValueError("dropout and word_dropout must be in [0, 1)")

        self.config = {
            "vocab_size": int(vocab_size),
            "num_tags": int(num_tags),
            "char_vocab_size": int(char_vocab_size),
            "embedding_dim": int(embedding_dim),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "char_emb_dim": int(char_emb_dim),
            "char_num_filters": int(char_num_filters),
            "char_kernel_sizes": [int(k) for k in char_kernel_sizes],
            "use_ortho": bool(use_ortho),
            "ortho_proj_dim": int(ortho_proj_dim),
            "dropout": float(dropout),
            "word_dropout": float(word_dropout),
        }

        self.word_dropout = float(word_dropout)
        self.word_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        input_dim = embedding_dim

        self.char_encoder = None
        if char_vocab_size > 0 and char_emb_dim > 0 and char_num_filters > 0:
            self.char_encoder = CharCNNEncoder(
                char_vocab_size,
                char_emb_dim=char_emb_dim,
                num_filters=char_num_filters,
                kernel_sizes=char_kernel_sizes,
                dropout=min(dropout, 0.25),
            )
            input_dim += self.char_encoder.out_dim

        self.use_ortho = bool(use_ortho)
        self.ortho_proj = None
        if self.use_ortho:
            if ortho_proj_dim > 0:
                self.ortho_proj = nn.Sequential(
                    nn.Linear(ORTHO_DIM, ortho_proj_dim),
                    nn.ReLU(),
                )
                input_dim += ortho_proj_dim
            else:
                input_dim += ORTHO_DIM

        self.input_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def _emissions(self, word_ids, mask, char_ids=None, ortho_feats=None):
        if self.training and self.word_dropout > 0.0:
            drop_mask = (word_ids > 1) & (torch.rand_like(word_ids, dtype=torch.float32) < self.word_dropout)
            word_ids = word_ids.masked_fill(drop_mask, 1)

        parts = [self.word_embedding(word_ids)]
        if self.char_encoder is not None:
            if char_ids is None:
                raise ValueError("char_ids required when char_encoder is enabled")
            parts.append(self.char_encoder(char_ids, mask))
        if self.use_ortho:
            if ortho_feats is None:
                raise ValueError("ortho_feats required when use_ortho is enabled")
            parts.append(self.ortho_proj(ortho_feats) if self.ortho_proj is not None else ortho_feats)

        features = self.input_dropout(torch.cat(parts, dim=-1))
        lengths = mask.long().sum(dim=1).cpu()
        packed = pack_padded_sequence(features, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=word_ids.size(1))
        return self.classifier(self.output_dropout(lstm_out))

    def loss(self, word_ids, tags, mask, *, char_ids=None, ortho_feats=None, reduction="token_mean"):
        """Compute joint BiLSTM + CRF negative log-likelihood loss."""
        emissions = self._emissions(word_ids, mask, char_ids=char_ids, ortho_feats=ortho_feats)
        return self.crf(emissions, tags, mask, reduction=reduction)

    def decode(self, word_ids, mask, *, char_ids=None, ortho_feats=None):
        """Predict optimal BIO tag ID sequences for a batch."""
        emissions = self._emissions(word_ids, mask, char_ids=char_ids, ortho_feats=ortho_feats)
        return self.crf.decode(emissions, mask)


def iter_bucketed_batches(lengths, *, max_batch_size=32, max_tokens_per_batch=8192,
                          shuffle=True, seed=42):
    """Yield index batches grouped by similar sequence length to minimize padding."""
    indices = list(range(len(lengths)))
    if not indices:
        return
    rng = random.Random(seed)
    if shuffle:
        # Sort by noisy length so each epoch forms fresh, tightly padded batches.
        indices.sort(key=lambda idx: lengths[idx] * (0.9 + 0.2 * rng.random()))
    else:
        indices.sort(key=lambda idx: lengths[idx])

    batches = []
    current = []
    max_len = 0
    for idx in indices:
        length = max(1, lengths[idx])
        candidate_max = max(max_len, length)
        if current and (
            len(current) >= max_batch_size
            or candidate_max * (len(current) + 1) > max_tokens_per_batch
        ):
            batches.append(current)
            current = [idx]
            max_len = length
        else:
            current.append(idx)
            max_len = candidate_max
    if current:
        batches.append(current)

    if shuffle:
        rng.shuffle(batches)
    for batch in batches:
        yield batch


def save_checkpoint(path, model, *, word2idx, char2idx, label2id, metadata=None):
    """Persist model weights, vocabularies, label mapping, and config atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_config": model.config,
        "word2idx": word2idx,
        "char2idx": char2idx,
        "label2id": label2id,
        "metadata": metadata or {},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path, device="cpu"):
    """Load a saved BiLSTM-CRF checkpoint and reconstruct the model in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = BiLSTMCRF(**payload["model_config"])
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


class BiLSTMCRFPredictor:
    """Load a trained BiLSTM-CRF checkpoint and predict character spans."""

    def __init__(self, checkpoint_path, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 8))
        self.model, payload = load_checkpoint(checkpoint_path, device=self.device)
        self.word2idx = payload["word2idx"]
        self.char2idx = payload["char2idx"]
        self.label2id = payload["label2id"]
        self.id2label = {int(idx): label for label, idx in self.label2id.items()}
        self.use_char = self.model.char_encoder is not None
        self.use_ortho = self.model.use_ortho

    def predict_spans(self, text):
        """Predict labeled half-open character spans for one raw document."""
        return self.predict_spans_batch([text])[0]

    def predict_spans_batch(self, texts, *, batch_size=64, max_tokens_per_batch=16384):
        """Predict labeled half-open character spans for a sequence of raw texts."""
        texts = list(texts)
        if not texts:
            return []

        tokenized = [tokenize_with_offsets(text) for text in texts]
        results = [[] for _ in texts]
        non_empty_indices = [i for i, (tokens, _) in enumerate(tokenized) if tokens]
        if not non_empty_indices:
            return results

        non_empty_lengths = [len(tokenized[i][0]) for i in non_empty_indices]
        self.model.eval()
        with torch.no_grad():
            for local_batch in iter_bucketed_batches(
                non_empty_lengths,
                max_batch_size=batch_size,
                max_tokens_per_batch=max_tokens_per_batch,
                shuffle=False,
            ):
                orig_indices = [non_empty_indices[k] for k in local_batch]
                examples = [{"tokens": tokenized[i][0]} for i in orig_indices]
                batch = collate_batch(
                    examples,
                    self.word2idx,
                    self.char2idx,
                    use_char=self.use_char,
                    use_ortho=self.use_ortho,
                )
                word_ids = batch["word_ids"].to(self.device)
                mask = batch["mask"].to(self.device)
                char_ids = batch["char_ids"].to(self.device) if batch["char_ids"] is not None else None
                ortho_feats = batch["ortho_feats"].to(self.device) if batch["ortho_feats"] is not None else None

                pred_tag_ids = self.model.decode(
                    word_ids, mask, char_ids=char_ids, ortho_feats=ortho_feats
                )
                for doc_idx, tag_ids in zip(orig_indices, pred_tag_ids):
                    offsets = tokenized[doc_idx][1]
                    labels = [self.id2label[tid] for tid in tag_ids]
                    results[doc_idx] = bio_to_spans(offsets, labels)

        return results
