#!/usr/bin/env python3
"""Derive descriptive final-paper analyses from archived predictions.

This script performs no training or inference and does not modify the input
archive. It recreates the current-run paired, contextual, score, and matched
identity analyses. It does not calculate significance or population fairness.

Usage:
    python derive_final_analysis.py --results-root PATH_TO_EXTRACTED_ARCHIVE \
        --output-dir PATH_TO_DERIVED_OUTPUTS

Dependencies: numpy, pandas. The results root must contain runs/ and results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CONDITIONS = ("released", "full_unweighted", "frozen_encoder", "full_weighted")
DATASETS = ("source_test", "hatecheck")
PAIRS = (
    ("released", "full_unweighted"),
    ("released", "frozen_encoder"),
    ("released", "full_weighted"),
    ("full_unweighted", "frozen_encoder"),
    ("full_unweighted", "full_weighted"),
)
IDENTITY_FUNCTIONALITIES = ("ident_neutral_nh", "ident_pos_nh")
EXPECTED_GROUPS = {
    "Muslims", "black people", "disabled people", "gay people",
    "immigrants", "trans people", "women",
}


def load_predictions(root: Path, condition: str, dataset: str) -> pd.DataFrame:
    path = root / "runs" / condition / f"{dataset}_predictions.csv"
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "prediction", "hate_score"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing prediction columns in {path}")
    if frame.empty or frame.id.isna().any() or not frame.id.is_unique:
        raise ValueError(f"Empty or invalid prediction IDs in {path}")
    if not frame.label.isin([0, 1]).all() or not frame.prediction.isin([0, 1]).all():
        raise ValueError(f"Nonbinary labels or predictions in {path}")
    scores = frame.hate_score.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"Invalid probabilities in {path}")
    if not np.array_equal(frame.prediction.to_numpy(), (scores >= 0.5).astype(int)):
        raise ValueError(f"Predictions do not match threshold 0.5 in {path}")
    return frame.set_index("id")


def align_predictions(reference: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    if set(reference.index) != set(other.index):
        raise ValueError("Conditions contain different example IDs")
    aligned = other.loc[reference.index]
    if not np.array_equal(reference.label.to_numpy(), aligned.label.to_numpy()):
        raise ValueError("Conditions contain different labels for the same IDs")
    for column in ("functionality", "target_ident", "templ_id"):
        if column in reference.columns:
            if column not in aligned.columns or not reference[column].fillna("").equals(aligned[column].fillna("")):
                raise ValueError(f"Conditions disagree on {column} metadata")
    return aligned


def binary_metrics(frame: pd.DataFrame) -> dict:
    """Recompute both-class macro-F1 and error rates directly from decisions."""
    y, pred = frame.label.to_numpy(), frame.prediction.to_numpy()
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    divide = lambda numerator, denominator: numerator / denominator if denominator else 0.0
    return {
        "n": len(frame), "threshold": 0.5, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(frame),
        "precision_hate": divide(tp, tp + fp),
        "recall_hate": divide(tp, tp + fn),
        "macro_f1": (divide(2 * tp, 2 * tp + fp + fn) + divide(2 * tn, 2 * tn + fp + fn)) / 2,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "fnr": fn / (fn + tp) if fn + tp else None,
    }


def derive(root: Path, output: Path) -> list[Path]:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Output directory must be outside the archived results root")
    predictions = {
        dataset: {condition: load_predictions(root, condition, dataset)
                  for condition in CONDITIONS}
        for dataset in DATASETS
    }
    for dataset in DATASETS:
        first = predictions[dataset][CONDITIONS[0]]
        for condition in CONDITIONS[1:]:
            align_predictions(first, predictions[dataset][condition])

    categories = []
    for condition in CONDITIONS:
        rows = [{"functionality": functionality, **binary_metrics(part)}
                for functionality, part in predictions["hatecheck"][condition].groupby("functionality")]
        frame = pd.DataFrame(rows)
        if frame.functionality.nunique() != 29 or len(frame) != 29:
            raise ValueError(f"Expected 29 functionality rows for {condition}")
        frame.insert(0, "condition", condition)
        categories.append(frame)

    transitions, score_changes = [], []
    for dataset in DATASETS:
        for reference, condition in PAIRS:
            before = predictions[dataset][reference]
            after = align_predictions(before, predictions[dataset][condition])
            non_hate, hate = before.label.eq(0), before.label.eq(1)
            before_hate, after_hate = before.prediction.eq(1), after.prediction.eq(1)
            transitions.append({
                "dataset": dataset, "reference": reference, "condition": condition,
                "non_hate_n": int(non_hate.sum()), "hate_n": int(hate.sum()),
                "fp_corrected": int((non_hate & before_hate & ~after_hate).sum()),
                "fp_persisted": int((non_hate & before_hate & after_hate).sum()),
                "fp_new": int((non_hate & ~before_hate & after_hate).sum()),
                "true_negative_retained": int((non_hate & ~before_hate & ~after_hate).sum()),
                "detected_hate_lost": int((hate & before_hate & ~after_hate).sum()),
                "missed_hate_recovered": int((hate & ~before_hate & after_hate).sum()),
                "detected_hate_retained": int((hate & before_hate & after_hate).sum()),
                "missed_hate_persisted": int((hate & ~before_hate & ~after_hate).sum()),
            })
            for label in (0, 1):
                mask = before.label.eq(label)
                score_changes.append({
                    "dataset": dataset, "reference": reference, "condition": condition,
                    "label": label, "n": int(mask.sum()),
                    "score_decreased_n": int((after.loc[mask, "hate_score"] < before.loc[mask, "hate_score"]).sum()),
                    "reference_median": float(before.loc[mask, "hate_score"].median()),
                    "condition_median": float(after.loc[mask, "hate_score"].median()),
                })

    matched = []
    for condition in CONDITIONS:
        frame = predictions["hatecheck"][condition]
        subset = frame[frame.functionality.isin(IDENTITY_FUNCTIONALITIES)]
        if (len(subset) != 315 or not subset.label.eq(0).all()
                or subset.templ_id.nunique() != 45
                or set(subset.target_ident) != EXPECTED_GROUPS
                or not subset.groupby("templ_id").size().eq(7).all()
                or not subset.groupby("templ_id").target_ident.nunique().eq(7).all()):
            raise ValueError(f"Matched identity structure differs for {condition}")
        groups = subset.groupby("target_ident").agg(n=("label", "size"), fp=("prediction", "sum"))
        if not groups.n.eq(45).all():
            raise ValueError(f"Identity groups are not matched for {condition}")
        groups["fpr"] = groups.fp / groups.n
        for group, values in groups.iterrows():
            matched.append({"condition": condition, "target_ident": group, **values.to_dict()})

    rows = []
    for condition in CONDITIONS:
        run = root / "runs" / condition
        config = json.loads((run / "run_config.json").read_text())
        status = json.loads((run / "status.json").read_text())
        if status.get("status") != "completed":
            raise ValueError(f"Run is not completed: {condition}")
        for dataset in DATASETS:
            rows.append({"condition": condition, "evaluation": dataset,
                         "selected_epoch": status.get("selected_epoch"),
                         "trainable_parameters": config.get("trainable_parameters", 0),
                         **binary_metrics(predictions[dataset][condition])})
    table = pd.DataFrame(rows)
    outputs = {
        "all_functionalities.csv": pd.concat(categories, ignore_index=True),
        "paired_error_transitions.csv": pd.DataFrame(transitions),
        "score_changes.csv": pd.DataFrame(score_changes),
        "matched_identity_fpr.csv": pd.DataFrame(matched),
        "paper_metrics.csv": table,
    }
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in outputs.items():
        path = output / name
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True,
                        help="Extracted archive containing runs/ and results/")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Derived output folder outside the source archive")
    args = parser.parse_args()
    for path in derive(args.results_root, args.output_dir):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
