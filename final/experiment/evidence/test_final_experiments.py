"""CPU software checks. Synthetic fixtures are not NLP research measurements."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import final_experiments as exp


def _frame():
    return pd.DataFrame({
        "id": ["c0", "c1", "c2", "c3", "c4", "c5"],
        "label": [0, 0, 0, 1, 1, 1],
        "text": ["synthetic fixture"] * 6,
        "functionality": ["a", "a", "b", "b", "c", "c"],
        "target_ident": ["fixture"] * 6,
        "templ_id": [0, 1, 2, 3, 4, 5],
    })


def _contract(condition):
    return {
        "condition": condition,
        "config": {"threshold": 0.5},
        "datasets": {"fixture": True},
        "source_sha256": {"fixture": "synthetic"},
        "environment": {"device": "cpu test only"},
        "model_id": "synthetic fixture",
        "model_revision": "synthetic fixture",
    }


def _complete_fixture(root, condition, complete=True):
    run_dir, reused = exp._start(root, condition, _contract(condition))
    assert not reused
    for split in exp.EVAL_SPLITS:
        exp._save_evaluation(run_dir, split, _frame(), np.array([0.01, 0.5, 0.8, 0.9, 0.49, 0.2]))
    config = exp._read(run_dir / "run_config.json")
    config["trainable_parameters"] = 34
    if condition != "released":
        config["selected_epoch"] = 1
        pd.DataFrame({"epoch": [1, 2], "validation_macro_f1": [1 / 3, 1 / 3]}).to_csv(
            run_dir / "training_history.csv", index=False)
    exp._json(run_dir / "run_config.json", config)
    if complete:
        exp._complete(run_dir, None if condition == "released" else 1)
    return run_dir


def test_inverse_frequency_weights_and_output_mapping():
    train_labels = np.r_[np.zeros(10601, dtype=int), np.ones(4743, dtype=int)]
    expected = np.array([15344 / (2 * 10601), 15344 / (2 * 4743)])
    positive_one = exp.class_weights(train_labels, hate_index=1)
    positive_zero = exp.class_weights(train_labels, hate_index=0)
    np.testing.assert_allclose(positive_one, expected, rtol=1e-6)
    np.testing.assert_allclose(positive_zero, expected[::-1], rtol=1e-6)
    assert np.isclose(positive_one[train_labels].mean(), 1.0)
    with pytest.raises(ValueError, match="Both training classes"):
        exp.class_weights([0, 0, 0], hate_index=1)


def test_weighted_loss_is_fixed_example_mean_and_accumulates_correctly():
    logits = torch.tensor([[2.0, -1.0], [-0.5, 0.2], [0.3, 0.7], [-0.1, 1.3]], requires_grad=True)
    labels = torch.tensor([0, 0, 0, 1])
    weights = torch.tensor(exp.class_weights(labels.numpy(), hate_index=1))
    manual = -(torch.log_softmax(logits, dim=-1)[torch.arange(4), labels] * weights[labels]).sum() / 4
    torch.testing.assert_close(exp.classification_loss(logits, labels, weights), manual)
    exp.classification_loss(logits, labels, weights).backward()
    full_gradient = logits.grad.clone()
    split_logits = logits.detach().clone().requires_grad_(True)
    for start in (0, 2):
        (exp.classification_loss(split_logits[start:start + 2], labels[start:start + 2], weights) / 2).backward()
    torch.testing.assert_close(split_logits.grad, full_gradient)
    # In a nonrepresentative minibatch, fixed-example normalization differs
    # deliberately from the default target-weight-normalized weighted mean.
    fixed = exp.classification_loss(logits[:2], labels[:2], weights)
    conventional = torch.nn.functional.cross_entropy(logits[:2], labels[:2], weight=weights)
    assert not torch.isclose(fixed, conventional)


def test_tiny_bert_freeze_preserves_encoder_and_updates_head():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = BertForSequenceClassification(BertConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, num_labels=2,
        hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
    ))
    before_encoder = exp.parameter_hash(model.base_model)
    before_head = exp.parameter_hash(model.classifier)
    info = exp.configure_trainable(model, "frozen_encoder")
    assert info["trainable_parameters"] == 16 * 2 + 2
    assert set(info["trainable_parameter_names"]) == {"classifier.weight", "classifier.bias"}
    assert model.is_gradient_checkpointing is False
    model.train()
    assert model.base_model.training
    assert all(m.training for m in model.base_model.modules() if isinstance(m, torch.nn.Dropout))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    logits = model(input_ids=torch.tensor([[1, 2, 3, 0], [1, 4, 5, 6]]),
                   attention_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])).logits
    exp.classification_loss(logits, torch.tensor([0, 1])).backward()
    assert all(p.grad is None for p in model.base_model.parameters())
    optimizer.step()
    assert exp.parameter_hash(model.base_model) == before_encoder
    assert exp.parameter_hash(model.classifier) != before_head
    full_info = exp.configure_trainable(model, "full_unweighted")
    assert all(p.requires_grad for p in model.parameters())
    assert full_info["trainable_parameters"] == full_info["total_parameters"]
    assert model.is_gradient_checkpointing


def test_confusion_metrics_and_exported_predictions_exclude_text(tmp_path):
    metrics = exp._save_evaluation(tmp_path, "hatecheck", _frame(),
                                   np.array([0.01, 0.5, 0.8, 0.9, 0.49, 0.2]))
    assert {k: metrics[k] for k in ("tn", "fp", "fn", "tp")} == {"tn": 1, "fp": 2, "fn": 2, "tp": 1}
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["macro_f1"] == pytest.approx(1 / 3)
    assert metrics["fpr"] == pytest.approx(2 / 3)
    assert metrics["fnr"] == pytest.approx(2 / 3)
    predictions = pd.read_csv(tmp_path / "hatecheck_predictions.csv")
    assert "text" not in predictions
    assert predictions.prediction.tolist() == [0, 1, 1, 1, 0, 0]


def test_completed_outputs_are_reusable_only_with_same_contract(tmp_path):
    run_dir = _complete_fixture(tmp_path, "full_unweighted")
    assert exp.verify_completed(run_dir)["status"] == "completed"
    assert exp._start(tmp_path, "full_unweighted", _contract("full_unweighted"))[1] is True
    changed = copy.deepcopy(_contract("full_unweighted"))
    changed["config"]["threshold"] = 0.7
    with pytest.raises(RuntimeError, match="different data, code, or runtime settings"):
        exp._start(tmp_path, "full_unweighted", changed)


def test_completed_prediction_tampering_is_rejected(tmp_path):
    run_dir = _complete_fixture(tmp_path, "released")
    path = run_dir / "hatecheck_predictions.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(RuntimeError, match="Missing or changed completed-run artifact"):
        exp.verify_completed(run_dir)


def test_missing_evaluation_artifact_cannot_be_marked_complete(tmp_path):
    run_dir = _complete_fixture(tmp_path, "released", complete=False)
    (run_dir / "source_test_predictions.csv").unlink()
    with pytest.raises(RuntimeError, match="missing or empty artifact"):
        exp._complete(run_dir, None)
    assert exp._read(run_dir / "status.json")["status"] != "completed"


def test_validation_tie_must_select_earlier_epoch(tmp_path):
    run_dir = _complete_fixture(tmp_path, "full_unweighted", complete=False)
    # Synthetic validation scores are tied: selecting epoch 2 is invalid.
    config = exp._read(run_dir / "run_config.json")
    config["selected_epoch"] = 2
    exp._json(run_dir / "run_config.json", config)
    with pytest.raises(RuntimeError, match="Selected checkpoint disagrees"):
        exp._complete(run_dir, 2)
    assert exp._read(run_dir / "status.json")["status"] != "completed"


def test_comparison_and_archive_keep_failure_status_without_fabricated_scores(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    _complete_fixture(root, "released")
    _complete_fixture(root, "full_unweighted")
    run_dir, _ = exp._start(root, "frozen_encoder", _contract("frozen_encoder"))
    exp._failure(run_dir, RuntimeError("synthetic interrupted-run fixture"))
    with pytest.raises(RuntimeError, match="interrupted or is unfinished"):
        exp._start(root, "frozen_encoder", _contract("frozen_encoder"))
    table = exp.write_comparison(root)
    assert set(table.condition) == {"released", "full_unweighted"}
    assert len(table) == 6
    status = pd.read_csv(root / "results" / "final_run_status.csv").set_index("condition")
    assert status.loc["frozen_encoder", "status"] == "interrupted_or_failed"
    assert status.loc["full_weighted", "status"] == "not_run"
    (root / "project.py").write_text("# Synthetic code artifact for software check only\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "raw.csv").write_text("text\nprivate synthetic input\n")
    (root / "checkpoints" / "best").mkdir(parents=True)
    (root / "checkpoints" / "best" / "model.safetensors").write_bytes(b"fixture")
    archive = exp.export_results(root)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert "project.py" in names
        assert "runs/frozen_encoder/status.json" in names
        assert not any(name.startswith(("data/", "checkpoints/")) for name in names)
        manifest = json.loads(z.read("EXPORT_MANIFEST.json"))
        assert manifest["includes_raw_text"] is False
        assert manifest["includes_model_weights"] is False
        for name, metadata in manifest["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == metadata["sha256"]
    # An accidentally added raw-text CSV in an otherwise allowed directory
    # must stop export, not silently expose the input text.
    (root / "results" / "accidental_raw.csv").write_text("text\nprivate synthetic input\n")
    with pytest.raises(ValueError, match="Raw text detected"):
        exp.export_results(root)

