"""Data and source checks for Jaida Calvin's final NLP experiment notebook."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import project

SOURCE_REPO = "JaiMayrie/nlp-hate-speech-false-positives"
SOURCE_COMMIT = "7e1df4e5ee89865a3c71987937303ab5474cd3dc"
SPLIT_BLOBS = {
    "train": "8920b31fed04bbf6e0bc86eaaa0b13105d1ec56d",
    "val": "97b9d4aa236b8e99d9e8302b38630e83b7ca7154",
    "test": "9c4ddd2e4b423af65464df70b40ae1b410aa1e77",
}
EXPECTED_COUNTS = {
    "train": (15344, 10601, 4743),
    "val": (1921, 1328, 593),
    "test": (1923, 1329, 594),
}


def git_blob_sha(payload: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()


def prepare_verified_data(root: str | Path):
    """Download locked raw data and prove that prepared IDs match Update 1."""
    root = Path(root)
    for filename in ("resources_lock.json", "model_revisions.json"):
        if not (root / "results" / filename).is_file():
            raise RuntimeError("Run the notebook setup cell first; the fixed source locks are missing.")
    frames, hc, audit = project.prepare_data(root)
    checks = {}
    columns = ["id", "label_original", "label"]
    for split, blob in SPLIT_BLOBS.items():
        frame = frames[split]
        actual_counts = (len(frame), int((frame.label == 0).sum()), int((frame.label == 1).sum()))
        if actual_counts != EXPECTED_COUNTS[split]:
            raise RuntimeError(f"{split} counts changed: {actual_counts}; stop before training.")
        relative = f"results/hatexplain_{split}_ids.csv"
        local = root / "reference" / "split_ids" / Path(relative).name
        url = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{relative}"
        payload = local.read_bytes() if local.exists() else project.get_bytes(url)
        if git_blob_sha(payload) != blob:
            raise RuntimeError(f"The saved {split} identifier file does not match the original repository.")
        expected = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
        actual = frame[columns].astype(str).reset_index(drop=True)
        if not actual.equals(expected[columns].reset_index(drop=True)):
            raise RuntimeError(f"Prepared {split} IDs or labels differ from the original experiment.")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(payload)
        checks[split] = {
            "n": len(frame), "ids_and_labels_match_original": True,
            "source_commit": SOURCE_COMMIT, "source_blob_sha1": blob,
            "source_file_sha256": hashlib.sha256(payload).hexdigest(),
        }
    expected_hc = (3728, 1165, 2563, 29)
    actual_hc = (len(hc), int((hc.label == 0).sum()), int((hc.label == 1).sum()), hc.functionality.nunique())
    if actual_hc != expected_hc:
        raise RuntimeError(f"HateCheck counts changed: {actual_hc}.")
    project.write_json(root / "evidence" / "prepared_data_checks.json", {
        "checked_utc": project.now_utc(), "splits": checks,
        "hatecheck_counts_match": True,
        "note": "Data verification, not a model-performance experiment.",
    })
    print("Verified: all train/validation/test IDs and labels match the original experiment.")
    print("HateCheck is reserved for diagnostic evaluation. Data checks do not produce model-performance results.")
    return frames, hc, audit
