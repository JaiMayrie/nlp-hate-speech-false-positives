"""Final DeHateBERT experiments for Jaida Calvin's NLP project.

AI tools assisted with editing the report, and checking the analysis. The author executed the experiments in Google Colab. This module contains no fabricated experiment results.
Use the accompanying Colab notebook with a GPU. Original Update 1/2 artifacts
remain historical references; new variants are compared with a current-run control.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import gc
import hashlib
import json
import math
import re
import zipfile

import numpy as np
import pandas as pd
import project

MODEL_ID = "Hate-speech-CNERG/dehatebert-mono-english"
MODEL_REVISION = "25d0e4d9122d2a5c283e07405a325e3dfd4a73b3"
SOURCE_COMMIT = "7e1df4e5ee89865a3c71987937303ab5474cd3dc"
CONFIG = {"seed": 42, "epochs": 2, "learning_rate": 2e-5, "batch_size": 8,
          "eval_batch_size": 16, "gradient_accumulation": 2, "max_length": 128,
          "weight_decay": 0.01, "warmup_ratio": 0.1, "threshold": 0.5}
VARIANTS = ("full_unweighted", "frozen_encoder", "full_weighted")
CONDITIONS = ("released",) + VARIANTS
EXPECTED = {"train": (15344, 10601, 4743), "val": (1921, 1328, 593),
            "test": (1923, 1329, 594), "hatecheck": (3728, 1165, 2563)}
RESOURCE_SHA256 = {
    "hatexplain": "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
    "hatexplain_splits": "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
    "hatecheck": "ecf0dc1e93fccc90b6f880e632b19e635c0f0a68b3157915a9e20b6938f121cf",
}
EVAL_SPLITS = ("validation", "source_test", "hatecheck")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_data(frames: dict[str, pd.DataFrame], hc: pd.DataFrame) -> dict:
    """Check fixed counts, label meanings, IDs, and text-disjoint data partitions."""
    identities, text_keys, signatures = set(), set(), {}
    for name in ("hatecheck", "test", "val", "train"):
        frame = hc if name == "hatecheck" else frames[name]
        required = {"id", "label", "text", "key"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Missing required data columns in {name}.")
        if frame["id"].isna().any() or not frame["id"].astype(str).is_unique:
            raise ValueError(f"Missing or repeated IDs in {name}.")
        if not frame["label"].isin([0, 1]).all() or frame["text"].isna().any():
            raise ValueError(f"Invalid labels or missing text in {name}.")
        counts = (len(frame), int((frame.label == 0).sum()), int((frame.label == 1).sum()))
        if counts != EXPECTED[name]:
            raise ValueError(f"Unexpected {name} counts: {counts}; expected {EXPECTED[name]}.")
        keys = set(frame["text"].map(project.normal_key))
        if text_keys.intersection(keys):
            raise ValueError(f"Text overlap found in {name}; do not run an experiment.")
        text_keys.update(keys)
        if name != "hatecheck":
            ids = set(frame["id"].astype(str))
            if identities.intersection(ids):
                raise ValueError("HateXplain source split IDs overlap.")
            identities.update(ids)
            if not frame.label_original.map(project.LABEL_MAP).equals(frame.label):
                raise ValueError(f"Binary label mapping changed in {name}.")
        columns = ["id", "label", "text"]
        if name == "hatecheck":
            columns += ["functionality", "target_ident", "templ_id"]
            if frame.functionality.nunique() != 29:
                raise ValueError("HateCheck functionality count changed.")
        serialized = frame[columns].to_csv(index=False, lineterminator="\n").encode("utf-8")
        signatures[name] = {"n": counts[0], "non_hate": counts[1], "hate": counts[2],
                            "ordered_data_sha256": hashlib.sha256(serialized).hexdigest()}
    return signatures


def class_weights(labels: Any, hate_index: int) -> np.ndarray:
    """Return N/(2*n_c), in the model's output-index order, using train labels only."""
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all() or hate_index not in (0, 1):
        raise ValueError("Class weights require binary train labels and a verified hate index.")
    counts = np.bincount(y, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both training classes are required.")
    binary_order = len(y) / (2.0 * counts)
    model_order = np.empty(2, dtype=np.float32)
    model_order[hate_index] = binary_order[1]
    model_order[1 - hate_index] = binary_order[0]
    return model_order


def classification_loss(logits: Any, labels: Any, weights: Any = None):
    """Fixed-example mean: mean_i[w_yi * CE_i], NOT PyTorch's target-weight mean."""
    import torch.nn.functional as F
    return F.cross_entropy(logits.float(), labels, weight=weights, reduction="none").mean()


def parameter_hash(module: Any) -> str:
    """Hash exact parameter bytes without keeping a second full model in memory."""
    import torch
    digest = hashlib.sha256()
    for name, value in module.named_parameters():
        tensor = value.detach().contiguous().view(torch.uint8).cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def configure_trainable(model: Any, variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"Choose a variant from {VARIANTS}.")
    for p in model.parameters():
        p.requires_grad_(True)
    if variant == "frozen_encoder":
        if model.base_model is model or not hasattr(model, "classifier"):
            raise ValueError("Expected an encoder plus a separate classification head.")
        for p in model.base_model.parameters():
            p.requires_grad_(False)
        model.gradient_checkpointing_disable()
        expected = {id(p) for p in model.classifier.parameters()}
        actual = {id(p) for p in model.parameters() if p.requires_grad}
        if not actual or actual != expected:
            raise ValueError("Frozen-encoder run must train exactly the classifier parameters.")
    else:
        model.gradient_checkpointing_enable()
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    return {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameter_names": names,
            "gradient_checkpointing": variant != "frozen_encoder",
            "dropout_policy": "model.train() for all variants; encoder dropout remains active even when encoder weights are frozen"}


def _contract(root: Path, frames: dict, hc: pd.DataFrame, condition: str) -> dict:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected. Choose Runtime > Change runtime type > T4 GPU in Colab.")
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if not version or tuple(map(int, version.groups())) < (2, 6):
        raise RuntimeError("PyTorch 2.6 or newer is required; keep model-loading safety checks enabled.")
    lock_path = root / "results" / "resources_lock.json"
    model_lock = root / "results" / "model_revisions.json"
    lock = _read(lock_path)
    if {k: v["sha256"] for k, v in lock["sources"].items()} != RESOURCE_SHA256:
        raise ValueError("The dataset resource lock does not match the original experiment.")
    if _read(model_lock).get(MODEL_ID) != MODEL_REVISION:
        raise ValueError("The model revision does not match the original experiment.")
    sources = {"project.py": _sha(Path(project.__file__)),
               "final_experiments.py": _sha(Path(__file__)),
               "resources_lock.json": _sha(lock_path),
               "model_revisions.json": _sha(model_lock)}
    for filename in ("setup_final.py", "experiment_plan.json", "source_bundle.json"):
        if (root / filename).is_file():
            sources[filename] = _sha(root / filename)
    return {"protocol_version": "final-ablations-v1", "condition": condition,
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "original_repository_commit": SOURCE_COMMIT,
            "config": CONFIG.copy(), "datasets": validate_data(frames, hc),
            "environment": project.environment(),
            "source_sha256": sources,
            "selection": "highest validation macro-F1 among trained epochs; earlier epoch wins exact ties" if condition != "released" else "none; pinned released checkpoint",
            "loss_normalization": "mean over examples of per-example CE; weighted run uses N/(2*n_class) from train only; gradients average microbatch losses within each accumulation group",
            "evaluation": "threshold 0.5 for all splits; source test and HateCheck are evaluated only after checkpoint selection",
            "caveats": ["HateCheck-informed follow-up studies are exploratory.",
                        "Released-model upstream data exposure is not fully known; source-test results are held out from this project's training, not guaranteed unseen upstream.",
                        "One training seed; deterministic-algorithm warnings may allow small numerical differences."]}


def verify_completed(run_dir: Path) -> dict:
    status = _read(run_dir / "status.json")
    if status.get("status") != "completed":
        raise RuntimeError(f"Run is not complete: {run_dir.name}.")
    manifest_path = run_dir / "artifacts.json"
    if _sha(manifest_path) != status.get("artifacts_manifest_sha256"):
        raise RuntimeError(f"Artifact manifest changed for {run_dir.name}.")
    for relative, expected in _read(manifest_path).items():
        path = run_dir / relative
        if not path.is_file() or _sha(path) != expected:
            raise RuntimeError(f"Missing or changed completed-run artifact: {path.name}.")
    return status


def _start(root: Path, condition: str, contract: dict) -> tuple[Path, bool]:
    run_dir = root / "runs" / condition
    if run_dir.exists() and any(run_dir.iterdir()):
        if not (run_dir / "status.json").exists():
            raise RuntimeError(f"Unfinished files exist for {condition}. Export them before starting a separate run.")
        status = _read(run_dir / "status.json")
        if status.get("status") != "completed":
            raise RuntimeError(f"{condition} was interrupted or is unfinished. Export the current evidence and use a new experiment folder; do not overwrite this attempt.")
        verify_completed(run_dir)
        if _read(run_dir / "run_config.json")["contract"] != contract:
            raise RuntimeError(f"{condition} has completed outputs under different data, code, or runtime settings. Use a new experiment folder.")
        print(f"{condition}: verified saved outputs; training is not repeated.")
        return run_dir, True
    run_dir.mkdir(parents=True, exist_ok=True)
    _json(run_dir / "run_config.json", {"contract": contract, "started_utc": _now()})
    _json(run_dir / "status.json", {"status": "started", "condition": condition,
                                     "epochs_completed": 0, "started_utc": _now()})
    return run_dir, False


def _save_evaluation(run_dir: Path, split: str, frame: pd.DataFrame, scores: np.ndarray) -> dict:
    metrics = project.binary_metrics(frame.label, scores, CONFIG["threshold"])
    columns = ["id", "label"]
    if split == "hatecheck":
        columns += ["functionality", "target_ident", "templ_id"]
    pred = frame[columns].copy()
    pred["hate_score"] = scores
    pred["prediction"] = (scores >= CONFIG["threshold"]).astype(int)
    pred.to_csv(run_dir / f"{split}_predictions.csv", index=False)
    _json(run_dir / f"{split}_metrics.json", metrics)
    if split == "hatecheck":
        rows = []
        for name, group in pred.groupby("functionality", sort=True):
            rows.append({"functionality": name, **project.binary_metrics(group.label, group.hate_score)})
        pd.DataFrame(rows).to_csv(run_dir / "hatecheck_categories.csv", index=False)
        pred[pred.label != pred.prediction].to_csv(run_dir / "hatecheck_error_ids.csv", index=False)
    return metrics


def _complete(run_dir: Path, selected_epoch: int | None) -> None:
    # A manifest of a partial directory must never be mistaken for a complete run.
    old = _read(run_dir / "status.json")
    condition = old["condition"]
    required = ["run_config.json", "hatecheck_categories.csv", "hatecheck_error_ids.csv"]
    required += [f"{split}_{kind}.{suffix}" for split in EVAL_SPLITS
                 for kind, suffix in (("predictions", "csv"), ("metrics", "json"))]
    if condition != "released":
        required.append("training_history.csv")
    for filename in required:
        path = run_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Cannot complete {condition}; missing or empty artifact: {filename}.")
    config = _read(run_dir / "run_config.json")
    if config.get("contract", {}).get("condition") != condition:
        raise RuntimeError("Run configuration does not identify the expected condition.")
    for split in EVAL_SPLITS:
        metrics = _read(run_dir / f"{split}_metrics.json")
        pred = pd.read_csv(run_dir / f"{split}_predictions.csv", dtype={"id": str})
        if len(pred) != metrics["n"] or not len(pred) or not pred.id.is_unique:
            raise RuntimeError(f"Incomplete prediction rows for {condition}/{split}.")
    if condition != "released":
        history = pd.read_csv(run_dir / "training_history.csv")
        if history.epoch.tolist() != list(range(1, CONFIG["epochs"] + 1)):
            raise RuntimeError("Training history does not contain all required epochs.")
        expected_epoch = int(history.loc[history.validation_macro_f1.idxmax(), "epoch"])
        if selected_epoch != expected_epoch or config.get("selected_epoch") != expected_epoch:
            raise RuntimeError("Selected checkpoint disagrees with validation history.")
    artifacts = {str(p.relative_to(run_dir)): _sha(p) for p in sorted(run_dir.rglob("*"))
                 if p.is_file() and p.name not in {"status.json", "artifacts.json"} and p.suffix != ".tmp"}
    _json(run_dir / "artifacts.json", artifacts)
    _json(run_dir / "status.json", {**old, "status": "completed", "selected_epoch": selected_epoch,
                                     "completed_utc": _now(),
                                     "artifacts_manifest_sha256": _sha(run_dir / "artifacts.json")})


def _failure(run_dir: Path, exc: BaseException) -> None:
    old = _read(run_dir / "status.json")
    _json(run_dir / "status.json", {**old, "status": "interrupted_or_failed",
                                     "error_type": type(exc).__name__, "error": str(exc), "updated_utc": _now()})


def _load(root: Path, frames: dict, hc: pd.DataFrame):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    project.seed_everything(CONFIG["seed"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                               trust_remote_code=False)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    hate_index = project.positive_class_index(model.config.id2label)
    data = {"train": frames["train"], "validation": frames["val"],
            "source_test": frames["test"], "hatecheck": hc}
    loaders, truncations = {}, {}
    for split, frame in data.items():
        lengths = tokenizer(frame.text.tolist(), truncation=False, padding=False, return_length=True)["length"]
        truncations[split] = int(np.sum(np.asarray(lengths) > CONFIG["max_length"]))
        dataset = project.token_dataset(frame, tokenizer, CONFIG["max_length"], hate_index)
        batch = CONFIG["batch_size"] if split == "train" else CONFIG["eval_batch_size"]
        loaders[split] = project.make_loader(dataset, tokenizer, batch, split == "train", CONFIG["seed"])
    metadata = {"hate_index": hate_index, "id2label": {str(k): v for k, v in model.config.id2label.items()},
                "truncated_examples": truncations}
    return model, tokenizer, loaders, data, metadata


def run_released(root: str | Path, frames: dict, hc: pd.DataFrame) -> dict:
    """Evaluate the same pinned released checkpoint in the final-run environment."""
    import torch
    root = Path(root)
    contract = _contract(root, frames, hc, "released")
    run_dir, exists = _start(root, "released", contract)
    if exists:
        return _read(run_dir / "hatecheck_metrics.json")
    model = None
    try:
        model, tokenizer, loaders, data, details = _load(root, frames, hc)
        config = _read(run_dir / "run_config.json")
        _json(run_dir / "run_config.json", {**config, **details, "trainable_parameters": 0,
                                            "parameter_updates": False})
        device = torch.device("cuda")
        model.to(device)
        for split in EVAL_SPLITS:
            scores = project.infer_scores(model, loaders[split], device, details["hate_index"])
            _save_evaluation(run_dir, split, data[split], scores)
        _complete(run_dir, None)
        print("Released-checkpoint evaluation completed. These scores do not choose training settings.")
        return _read(run_dir / "hatecheck_metrics.json")
    except BaseException as exc:
        _failure(run_dir, exc)
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_variant(root: str | Path, frames: dict, hc: pd.DataFrame, variant: str) -> dict:
    """Run a controlled variant from the released model, select only on validation."""
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from tqdm.auto import tqdm
    if variant not in VARIANTS:
        raise ValueError(f"Choose a variant from {VARIANTS}.")
    root = Path(root)
    contract = _contract(root, frames, hc, variant)
    run_dir, exists = _start(root, variant, contract)
    if exists:
        return _read(run_dir / "hatecheck_metrics.json")
    model = optimizer = scheduler = None
    try:
        model, tokenizer, loaders, data, details = _load(root, frames, hc)
        details.update(configure_trainable(model, variant))
        details["classifier_before_sha256"] = parameter_hash(model.classifier)
        if variant == "frozen_encoder":
            details["encoder_before_sha256"] = parameter_hash(model.base_model)
        weights_np = class_weights(frames["train"].label, details["hate_index"]) if variant == "full_weighted" else None
        details["class_weights_model_order"] = weights_np.tolist() if weights_np is not None else [1.0, 1.0]
        details["class_weight_source"] = "HateXplain training labels only" if weights_np is not None else "none"
        config = _read(run_dir / "run_config.json")
        _json(run_dir / "run_config.json", {**config, **details})
        device = torch.device("cuda")
        model.to(device)
        weights = torch.tensor(weights_np, dtype=torch.float32, device=device) if weights_np is not None else None
        trainable = [p for p in model.parameters() if p.requires_grad]
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(s in n for s in no_decay)],
                   "weight_decay": CONFIG["weight_decay"]},
                  {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(s in n for s in no_decay)],
                   "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=CONFIG["learning_rate"])
        total_steps = math.ceil(len(loaders["train"]) / CONFIG["gradient_accumulation"]) * CONFIG["epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * CONFIG["warmup_ratio"]), total_steps)
        scaler = torch.amp.GradScaler("cuda")
        best_f1, selected_epoch, history, optimizer_steps = -1.0, None, [], 0
        checkpoint = root / "checkpoints" / variant / "best"
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, CONFIG["epochs"] + 1):
            model.train()  # Keep dropout policy identical even for the frozen encoder.
            total_loss, example_count, skipped_steps = 0.0, 0, 0
            bar = tqdm(loaders["train"], desc=f"{variant}: epoch {epoch}/{CONFIG['epochs']}")
            for step, batch in enumerate(bar):
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("labels")
                start = (step // CONFIG["gradient_accumulation"]) * CONFIG["gradient_accumulation"]
                group_size = min(CONFIG["gradient_accumulation"], len(loaders["train"]) - start)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**batch).logits
                    raw_loss = classification_loss(logits, labels, weights)
                    loss = raw_loss / group_size
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; this attempt must not be reported as complete.")
                scaler.scale(loss).backward()
                n = len(labels)
                total_loss += float(raw_loss.detach()) * n
                example_count += n
                if (step + 1) % CONFIG["gradient_accumulation"] == 0 or step + 1 == len(loaders["train"]):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                        optimizer_steps += 1
                    else:
                        skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                bar.set_postfix(loss=f"{total_loss / example_count:.4f}")
            scores = project.infer_scores(model, loaders["validation"], device, details["hate_index"])
            metrics = project.binary_metrics(frames["val"].label, scores)
            history.append({"epoch": epoch, "train_loss": total_loss / example_count,
                            "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"],
                            "optimizer_steps_total": optimizer_steps, "amp_skipped_steps_epoch": skipped_steps})
            pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
            if metrics["macro_f1"] > best_f1:
                best_f1, selected_epoch = metrics["macro_f1"], epoch
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)
                _save_evaluation(run_dir, "validation", frames["val"], scores)
            old_status = _read(run_dir / "status.json")
            _json(run_dir / "status.json", {**old_status, "status": "training", "epochs_completed": epoch,
                                             "selected_epoch_so_far": selected_epoch, "updated_utc": _now()})
            print(f"{variant}, epoch {epoch}: validation macro-F1 = {metrics['macro_f1']:.4f}")
        if optimizer_steps == 0 or selected_epoch is None:
            raise RuntimeError("No successful optimizer steps or no selected checkpoint.")
        del optimizer, scheduler, trainable
        optimizer = scheduler = None
        model.cpu()
        del model
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, trust_remote_code=False)
        details["classifier_after_sha256"] = parameter_hash(model.classifier)
        if details["classifier_after_sha256"] == details["classifier_before_sha256"]:
            raise RuntimeError("The selected classifier is unchanged; investigate the failed training update.")
        if variant == "frozen_encoder":
            details["encoder_after_sha256"] = parameter_hash(model.base_model)
            if details["encoder_after_sha256"] != details["encoder_before_sha256"]:
                raise RuntimeError("Frozen encoder parameters changed; the intended ablation is invalid.")
        details["selected_epoch"] = selected_epoch
        details["selected_validation_macro_f1"] = best_f1
        details["optimizer_steps_total"] = optimizer_steps
        _json(run_dir / "run_config.json", {**config, **details})
        model.to(device)
        for split in ("source_test", "hatecheck"):
            scores = project.infer_scores(model, loaders[split], device, details["hate_index"])
            _save_evaluation(run_dir, split, data[split], scores)
        _complete(run_dir, selected_epoch)
        print(f"Completed {variant}; epoch {selected_epoch} selected on validation. Results saved.")
        return _read(run_dir / "hatecheck_metrics.json")
    except BaseException as exc:
        _failure(run_dir, exc)
        raise
    finally:
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()


def write_comparison(root: str | Path) -> pd.DataFrame:
    """Only verified completed runs enter numeric tables; absent runs remain absent."""
    root = Path(root)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows, statuses, contracts = [], [], {}
    for condition in CONDITIONS:
        run_dir = root / "runs" / condition
        if not (run_dir / "status.json").exists():
            statuses.append({"condition": condition, "status": "not_run"})
            continue
        status = _read(run_dir / "status.json")
        statuses.append({"condition": condition, "status": status["status"]})
        if status["status"] != "completed":
            continue
        verify_completed(run_dir)
        config = _read(run_dir / "run_config.json")
        contracts[condition] = config["contract"]
        for split in EVAL_SPLITS:
            m = _read(run_dir / f"{split}_metrics.json")
            pred = pd.read_csv(run_dir / f"{split}_predictions.csv", dtype={"id": str})
            if not pred.id.is_unique or not np.array_equal(pred.prediction, (pred.hate_score >= 0.5).astype(int)):
                raise ValueError(f"Invalid prediction IDs or decisions in {condition}/{split}.")
            actual = project.binary_metrics(pred.label, pred.hate_score)
            for key, value in actual.items():
                if value is None and m[key] is None:
                    continue
                if not np.isclose(value, m[key], rtol=1e-10, atol=1e-10):
                    raise ValueError(f"Saved metrics disagree with predictions: {condition}/{split}/{key}.")
            rows.append({"condition": condition, "evaluation": split,
                         "selected_epoch": status.get("selected_epoch"),
                         "trainable_parameters": config.get("trainable_parameters", 0), **m})
    pd.DataFrame(statuses).to_csv(out / "final_run_status.csv", index=False)
    # Comparisons are valid only under identical sources, partitions and common settings.
    if contracts:
        first = next(iter(contracts.values()))
        for name, contract in contracts.items():
            for key in ("config", "datasets", "source_sha256", "environment", "model_id", "model_revision"):
                if contract[key] != first[key]:
                    raise ValueError(f"Cannot combine different experiment conditions: {name}/{key}.")
    table = pd.DataFrame(rows)
    if table.empty:
        print("No completed evaluations yet. This is a status check, not a result.")
        return table
    table.to_csv(out / "final_comparison.csv", index=False)
    for split in EVAL_SPLITS:
        table[table.evaluation == split].to_csv(out / f"final_{split}_comparison.csv", index=False)
    deltas = []
    for split in ("source_test", "hatecheck"):
        part = table[table.evaluation == split].set_index("condition")
        if "full_unweighted" not in part.index:
            continue
        for name in ("released", "frozen_encoder", "full_weighted"):
            if name not in part.index:
                continue
            delta = {"evaluation": split, "condition": name, "reference": "full_unweighted"}
            for metric in ("accuracy", "macro_f1", "recall_hate", "fpr", "fnr"):
                delta["delta_" + metric] = float(part.loc[name, metric] - part.loc["full_unweighted", metric])
            deltas.append(delta)
    if deltas:
        pd.DataFrame(deltas).to_csv(out / "final_ablation_deltas.csv", index=False)
    lines = ["# Final experiment status", "", "These tables contain verified completed runs only.",
             "Original Update 1/2 results are separate historical references, not new runs.",
             "Score columns are fractions; delta columns are absolute differences in fractions.",
             "All primary decisions use threshold 0.5. Validation selects checkpoints.",
             "Source-test and HateCheck results do not select configurations or thresholds.",
             "Follow-up studies are exploratory; one seed and uncertain upstream data exposure limit conclusions.",
             "", "```", pd.DataFrame(statuses).to_string(index=False), "```", "",
             "## HateCheck", "```", table[table.evaluation == "hatecheck"][["condition", "macro_f1", "recall_hate", "fpr", "fnr"]].to_string(index=False), "```", "",
             "Interpret false positives together with missed hate; no improvement is assumed."]
    (out / "FINAL_RESULTS_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table[table.evaluation == "hatecheck"][["condition", "macro_f1", "recall_hate", "fpr", "fnr"]].to_string(index=False))
    return table


def export_results(root: str | Path) -> Path:
    """Export code and measured evidence only; omit raw texts and large checkpoints."""
    root = Path(root)
    write_comparison(root)
    allowed_names = {"project.py", "final_experiments.py", "setup_final.py", "README_FINAL.md", "README.md",
                     "requirements_final.txt", "experiment_plan.json", "source_bundle.json",
                     "SOURCE_MANIFEST.json", "source_manifest.json"}
    allowed_suffixes = {".py", ".ipynb", ".json", ".csv", ".md", ".txt", ".png", ".pdf"}
    files = [p for p in root.iterdir() if p.is_file() and
             (p.name in allowed_names or (p.name.startswith("Jaida_NLP_Final_") and p.suffix == ".ipynb"))]
    for name in ("results", "runs", "evidence", "reference"):
        directory = root / name
        if directory.exists():
            files.extend(p for p in directory.rglob("*") if p.is_file() and p.suffix in allowed_suffixes
                         and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(directory).parts))
    files = sorted(set(files))
    for path in files:
        if path.suffix == ".csv":
            columns = set(pd.read_csv(path, nrows=0).columns)
            if columns.intersection({"text", "test_case", "post_tokens"}):
                raise ValueError(f"Raw text detected in an export CSV: {path.name}.")
    if not files:
        raise RuntimeError("No experiment files are ready to export.")
    manifest = {"exported_utc": _now(), "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                "includes_raw_text": False, "includes_model_weights": False,
                "files": {p.relative_to(root).as_posix(): {"sha256": _sha(p), "bytes": p.stat().st_size} for p in files}}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    archive = root.parent / f"Jaida_NLP_Final_Results_{stamp}.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(root))
        z.writestr("EXPORT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {archive.name}. It contains the actual completion status of every attempted run.")
    return archive
