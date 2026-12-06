# Final NLP experiments — Jaida Calvin

Project: **Evaluating False Positives in AI Hate-Speech Detection: Identity Mentions and Context**

## Run in Colab

Open Jaida_NLP_Final_Ablations.ipynb, save a copy in Drive, and choose a Python 3 runtime with a T4 GPU. Run the numbered cells from top to bottom. The notebook recreates its helper code, downloads fixed public dataset versions, verifies that the cleaned split IDs match the previous experiment, and exports the measurements.

There are three training jobs: a new full-fine-tuning control, a frozen-encoder variant, and a class-weighted variant. Each job uses the same pinned released DeHateBERT checkpoint. Released-model inference is also repeated. The new control makes the comparisons consistent within the current environment; the original Update 1 numbers are separately retained in reference/results/.

## Fixed experimental plan

- Model: Hate-speech-CNERG/dehatebert-mono-english.
- Model revision: 25d0e4d9122d2a5c283e07405a325e3dfd4a73b3.
- Original project snapshot: 7e1df4e5ee89865a3c71987937303ab5474cd3dc.
- Training: 15,344 cleaned HateXplain examples; hate=1, offensive/normal=0.
- Validation: 1,921 examples; selects the highest macro-F1 among the two trained epochs. Earlier epoch wins exact ties.
- Source test: 1,923 examples; evaluated after checkpoint selection. It was not evaluated in Update 1.
- HateCheck: 3,728 examples and 29 functionalities; diagnostic evaluation only.
- Settings: seed 42, two epochs, learning rate 2e-5, batch 8 with accumulation 2, evaluation batch 16, maximum length 128, AdamW, weight decay 0.01, warmup 10%, gradient clipping 1.0, FP16.
- Main threshold: 0.5 for every condition and dataset.
- Frozen encoder: only classifier parameters are trainable. Dropout remains active during training, as in the full variants. Encoder gradient checkpointing is disabled because its parameters do not require backward computation. Parameter hashes verify that the selected encoder is unchanged.
- Weighted objective: compute w_c = N/(2*n_c) using training labels only, then average w_y * cross_entropy over examples. This is a fixed-example mean, not PyTorch's default weighted mean divided by each batch's sum of target weights.

experiment_plan.json states the plan before execution. Runtime configurations record the actual libraries and GPU. One seed and possible nondeterministic GPU operations limit exact repeatability. Because HateCheck has already informed the next experiments, these comparisons are exploratory. The source test is held out from this project's additional training; unknown upstream training exposure prevents a guarantee that the released model has never seen it.

## Outputs and interpretation

runs/<condition>/ contains actual completion status, configuration, training history where relevant, selected-epoch details, validation/source-test/HateCheck predictions, metrics, and HateCheck category/error tables. Exported predictions contain IDs and scores rather than raw post text.

results/final_hatecheck_comparison.csv and results/final_source_test_comparison.csv contain only verified completed conditions. results/final_ablation_deltas.csv compares each variant with the new full/unweighted control. Metric values and deltas are fractions; multiply a delta by 100 to express percentage points.

The final summary checks that all four conditions completed. Interpret macro-F1, hate recall, false positives and false negatives together. Neither class weighting nor freezing is assumed to improve the results.

## Save your work

Each completed experiment offers a small backup ZIP. Keep those downloads until the final combined archive is downloaded. At the end:

1. Download the final Jaida_NLP_Final_Results_<timestamp>.zip.
2. In Colab, use **File > Download > Download .ipynb** to save the executed notebook, including its visible outputs.
3. Send the final ZIP and executed notebook back for the final-paper analysis.

The ZIP includes helper source files, settings, source locks, split IDs, predictions, summary tables and audit evidence. It excludes raw dataset text, package caches and large model checkpoints. An exported result archive alone does not restore model weights for future inference. The selected checkpoints remain in the current Colab session under checkpoints/ until that runtime is removed.

If a run stops with an error, save any existing backup and report the error. Completed matching runs can be reused within the same environment. Interrupted runs are preserved and are not silently overwritten; a new documented attempt uses a new experiment directory. Exact interrupted-training resume is not implemented.

## Reproduce from an exported archive

Extract the archive to a folder and install requirements_final.txt in a CUDA-capable PyTorch 2.6+ environment. From that folder:

~~~python
from pathlib import Path
from setup_final import prepare_verified_data
import final_experiments as experiment

root = Path(".").resolve()
frames, hatecheck, audit = prepare_verified_data(root)
# Reuse is allowed only for completed runs with matching data/code/environment.
experiment.run_released(root, frames, hatecheck)
for variant in experiment.VARIANTS:
    experiment.run_variant(root, frames, hatecheck, variant)
experiment.write_comparison(root)
~~~

For a fresh rerun, copy the helper source, README, plan and locked results/resources_lock.json / results/model_revisions.json into a new folder, rather than overwriting prior measurements.

## Sources

- Original project and prior measurements: https://github.com/JaiMayrie/nlp-hate-speech-false-positives/tree/7e1df4e5ee89865a3c71987937303ab5474cd3dc
- HateCheck paper: https://aclanthology.org/2021.acl-long.4/
- HateCheck data: https://github.com/paul-rottger/hatecheck-data
- HateXplain paper: https://arxiv.org/abs/2012.10289
- HateXplain data: https://github.com/hate-alert/HateXplain
- DeHateBERT: https://huggingface.co/Hate-speech-CNERG/dehatebert-mono-english
- PyTorch loss definition: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
- Colab help: https://research.google.com/colaboratory/faq.html

AI tools assisted with editing the report, and checking the analysis. The author executed the experiments in Google Colab.
