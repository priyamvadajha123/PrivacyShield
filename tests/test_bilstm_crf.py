import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from src.Models.bilstm_crf import (
    BiLSTMCRF,
    BiLSTMCRFPredictor,
    LinearChainCRF,
    _LinearChainCRFFunction,
    build_char_vocab,
    collate_batch,
    save_checkpoint,
)
from src.Models.bilstm_crf_experiment import (
    develop,
    development_split,
    evaluate_held_out,
)


def span(start, end, label):
    return {"start": start, "end": end, "label": label}


def synthetic_rows(first, count, *, include_metadata=False):
    records = []
    for i in range(first, first + count):
        name = f"Sample{i:04d}"
        code = str(100000 + i)
        for idx, variant in enumerate(("Contact", "Applicant")):
            text = f"{variant}: {name}. Ref: {code}. The review is pending."
            annotations = [
                dict(span(text.index(value), text.index(value) + len(value), label), text=value)
                for value, label in ((name, "person"), (code, "reference"))
            ]
            row = {"uid": i, "text": text, "spans": repr(annotations)}
            if include_metadata:
                row["domain"] = "Finance" if i % 2 == 0 else "Healthcare"
                row["document_format"] = "structured" if idx == 0 else "unstructured"
                row["locale"] = "us" if i % 2 == 0 else "intl"
            records.append(row)
    return pd.DataFrame(records)


def contextual_rows(first, count):
    """Only a neighboring cue distinguishes the two entity types for identical values."""
    rows = []
    for group in range(first, first + count):
        for cue, label in (("owner", "person"), ("asset", "reference")):
            value = f"Sample{group:04d}"
            text = f"Field {cue} {value} recorded."
            start = text.index(value)
            annotation = {
                "start": start,
                "end": start + len(value),
                "label": label,
                "text": value,
            }
            rows.append({"uid": group, "text": text, "spans": repr([annotation])})
    return pd.DataFrame(rows)


def _brute_force_crf(crf, emissions_1d, tags_1d):
    seq_len, num_tags = emissions_1d.shape

    def score_seq(seq):
        total = crf.start_transitions[seq[0]] + emissions_1d[0, seq[0]]
        for t in range(1, seq_len):
            total = total + crf.transitions[seq[t - 1], seq[t]] + emissions_1d[t, seq[t]]
        return total + crf.end_transitions[seq[-1]]

    all_scores = [score_seq(seq) for seq in itertools.product(range(num_tags), repeat=seq_len)]
    stacked = torch.stack(all_scores)
    log_z = torch.logsumexp(stacked, dim=0)
    gold = score_seq(tags_1d)
    best_idx = int(stacked.argmax().item())
    best_seq = list(list(itertools.product(range(num_tags), repeat=seq_len))[best_idx])
    return log_z - gold, best_seq


class LinearChainCRFTests(unittest.TestCase):
    def test_forward_and_viterbi_match_brute_force(self):
        torch.manual_seed(7)
        crf = LinearChainCRF(num_tags=3)
        emissions = torch.randn(2, 4, 3)
        tags = torch.tensor([[0, 1, 2, 1], [2, 0, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[True, True, True, True], [True, False, False, False]])

        nll = crf(emissions, tags, mask, reduction="none")
        decoded = crf.decode(emissions, mask)

        expected_nll_0, expected_path_0 = _brute_force_crf(crf, emissions[0], tags[0].tolist())
        expected_nll_1, expected_path_1 = _brute_force_crf(crf, emissions[1, :1], tags[1, :1].tolist())

        self.assertAlmostEqual(float(nll[0].item()), float(expected_nll_0.item()), places=5)
        self.assertAlmostEqual(float(nll[1].item()), float(expected_nll_1.item()), places=5)
        self.assertGreaterEqual(float(nll.min().item()), 0.0)
        self.assertEqual(decoded[0], expected_path_0)
        self.assertEqual(decoded[1], expected_path_1)

    def test_padding_invariance(self):
        torch.manual_seed(11)
        crf = LinearChainCRF(num_tags=4)
        emissions_short = torch.randn(1, 3, 4)
        tags_short = torch.tensor([[0, 2, 3]], dtype=torch.long)
        mask_short = torch.ones((1, 3), dtype=torch.bool)

        emissions_padded = torch.cat([emissions_short, torch.randn(1, 5, 4) * 50.0], dim=1)
        tags_padded = torch.cat([tags_short, torch.zeros((1, 5), dtype=torch.long)], dim=1)
        mask_padded = torch.cat([mask_short, torch.zeros((1, 5), dtype=torch.bool)], dim=1)

        loss_short = crf(emissions_short, tags_short, mask_short, reduction="sum")
        loss_padded = crf(emissions_padded, tags_padded, mask_padded, reduction="sum")
        self.assertAlmostEqual(float(loss_short.item()), float(loss_padded.item()), places=5)
        self.assertEqual(crf.decode(emissions_short, mask_short), crf.decode(emissions_padded, mask_padded))

    def test_custom_forward_backward_gradcheck(self):
        torch.manual_seed(19)
        crf = LinearChainCRF(num_tags=4).double()
        emissions = torch.randn(2, 4, 4, dtype=torch.float64, requires_grad=True)
        tags = torch.tensor([[0, 1, 2, 3], [2, 0, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[True, True, True, True], [True, False, False, False]])
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda em, s, e, tr: _LinearChainCRFFunction.apply(em, tags, mask, s, e, tr).sum(),
                (emissions, crf.start_transitions, crf.end_transitions, crf.transitions),
            )
        )


class BiLSTMCRFModelTests(unittest.TestCase):
    def test_joint_gradient_flow_and_token_edge_lengths(self):
        torch.manual_seed(3)
        word2idx = {"<PAD>": 0, "<UNK>": 1, ".": 2, "alice": 3}
        tokens = [".", "alice", "X" * 120]
        char2idx = build_char_vocab([tokens])
        label2id = {"O": 0, "B-person": 1, "I-person": 2}

        model = BiLSTMCRF(
            vocab_size=len(word2idx),
            num_tags=len(label2id),
            char_vocab_size=len(char2idx),
            embedding_dim=16,
            hidden_dim=16,
            num_layers=1,
            char_emb_dim=8,
            char_num_filters=8,
            dropout=0.1,
            word_dropout=0.0,
        )
        batch = collate_batch(
            [{"tokens": tokens, "labels": ["O", "B-person", "O"]}],
            word2idx,
            char2idx,
            label2id=label2id,
        )
        loss = model.loss(
            batch["word_ids"],
            batch["tags"],
            batch["mask"],
            char_ids=batch["char_ids"],
            ortho_feats=batch["ortho_feats"],
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"Zero gradient for {name}")

    def test_checkpoint_reload_and_empty_inputs(self):
        word2idx = {"<PAD>": 0, "<UNK>": 1, "hello": 2, "world": 3}
        char2idx = build_char_vocab([["Hello", "world"]])
        label2id = {"O": 0, "B-person": 1, "I-person": 2}
        model = BiLSTMCRF(
            vocab_size=len(word2idx),
            num_tags=len(label2id),
            char_vocab_size=len(char2idx),
            embedding_dim=16,
            hidden_dim=16,
            num_layers=1,
            char_emb_dim=8,
            char_num_filters=8,
        )
        with TemporaryDirectory() as root:
            ckpt = Path(root) / "model.pt"
            save_checkpoint(ckpt, model, word2idx=word2idx, char2idx=char2idx, label2id=label2id)
            predictor = BiLSTMCRFPredictor(ckpt, device="cpu")
            self.assertEqual(predictor.predict_spans(""), [])
            self.assertEqual(predictor.predict_spans("   \n\t "), [])
            single = predictor.predict_spans("Hello world")
            batched = predictor.predict_spans_batch(["", "Hello world", " "])
            self.assertEqual(batched, [[], single, []])


class BiLSTMCRFExperimentTests(unittest.TestCase):
    def test_split_keeps_uids_and_excludes_validation_text(self):
        source = synthetic_rows(0, 20)
        train, validation, _ = development_split(source)
        self.assertTrue(set(train.uid).isdisjoint(validation.uid))
        source.loc[source.uid == train.uid.iloc[0], "text"] = validation.text.iloc[0]
        train, same_validation, removed = development_split(source)
        self.assertEqual(removed, 2)
        self.assertTrue(set(train.text).isdisjoint(same_validation.text))
        self.assertEqual(validation.uid.tolist(), same_validation.uid.tolist())

    def test_contextual_disambiguation_learns_bidirectional_cues(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            contextual_rows(0, 60).to_parquet(data / "train.parquet")
            report = develop(
                data,
                data / "run",
                presets=("bilstm_crf",),
                config_overrides={
                    "embedding_dim": 24,
                    "hidden_dim": 32,
                    "num_layers": 1,
                    "char_emb_dim": 12,
                    "char_num_filters": 12,
                    "dropout": 0.1,
                    "word_dropout": 0.0,
                    "lr": 0.01,
                },
                epochs=20,
                batch_size=16,
                patience=8,
                min_word_freq=1,
                score_subgroups=False,
                device="cpu",
            )
            val_f1 = report["trials"]["bilstm_crf"]["validation"]["micro"]["f1"]
            self.assertGreaterEqual(val_f1, 0.95)

    def test_develop_selects_winner_and_held_out_gates(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            synthetic_rows(0, 30, include_metadata=True).to_parquet(data / "train.parquet")

            # Smoke run with max_train_groups must be rejected at held-out test stage.
            limited_run = data / "limited"
            develop(
                data,
                limited_run,
                presets=("bilstm_crf",),
                config_overrides={
                    "embedding_dim": 16,
                    "hidden_dim": 16,
                    "num_layers": 1,
                    "char_emb_dim": 8,
                    "char_num_filters": 8,
                    "dropout": 0.1,
                    "lr": 0.01,
                },
                epochs=3,
                max_train_groups=10,
                min_word_freq=1,
                device="cpu",
            )
            synthetic_rows(100, 5, include_metadata=True).to_parquet(data / "test.parquet")
            with self.assertRaisesRegex(ValueError, "unrestricted"):
                evaluate_held_out(data, limited_run, device="cpu")

            # Unrestricted run across two presets selects winner and passes disjoint held-out test.
            (data / "test.parquet").unlink()
            run = data / "run"
            report = develop(
                data,
                run,
                presets=("bilstm_crf", "word_only_ablation"),
                config_overrides={
                    "embedding_dim": 32,
                    "hidden_dim": 48,
                    "num_layers": 1,
                    "char_emb_dim": 16,
                    "char_num_filters": 16,
                    "dropout": 0.1,
                    "word_dropout": 0.05,
                    "lr": 0.01,
                },
                epochs=25,
                batch_size=8,
                patience=8,
                min_word_freq=2,
                score_train=True,
                device="cpu",
            )
            self.assertEqual(report, json.loads((run / "validation.json").read_text()))
            self.assertEqual(set(report["trials"]), {"bilstm_crf", "word_only_ablation"})
            selected = report["selected_config"]
            self.assertIn("validation_subgroups", report["trials"][selected])
            self.assertIn("training_scores", report["trials"][selected])

            # Leakage check rejects shared UID/text.
            synthetic_rows(0, 3, include_metadata=True).to_parquet(data / "test.parquet")
            with self.assertRaisesRegex(ValueError, "Held-out leakage"):
                evaluate_held_out(data, run, device="cpu")

            # Tampered checkpoint check.
            synthetic_rows(100, 5, include_metadata=True).to_parquet(data / "test.parquet")
            ckpt_path = run / f"{selected}.pt"
            orig_bytes = ckpt_path.read_bytes()
            ckpt_path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "changed since development"):
                evaluate_held_out(data, run, device="cpu")
            ckpt_path.write_bytes(orig_bytes)

            # Disjoint test succeeds and reports subgroup breakdowns.
            test_report = evaluate_held_out(data, run, device="cpu")
            self.assertEqual(test_report["scores"]["micro"]["support"], 20)
            self.assertGreater(test_report["scores"]["micro"]["f1"], 0.8)
            self.assertIn("locale", test_report["subgroups"])
            self.assertIn("document_format", test_report["subgroups"])
            self.assertIn("domain", test_report["subgroups"])
            self.assertIn("document_length_tokens", test_report["subgroups"])
            self.assertIn("entity_frequency_tier", test_report["subgroups"])

            # Do not overwrite existing held-out report.
            with self.assertRaises(FileExistsError):
                evaluate_held_out(data, run, device="cpu")
