# Final experiments and paper

The executed December 6, 2026 notebook completed the released-model evaluation
and three training jobs. All four conditions have saved validation, reserved
HateXplain test, and HateCheck predictions. The final paper reports two training
ablations: freezing the encoder and applying training-class weights.

| Item | Location |
|---|---|
| Paper and editable source | [report/](report/) |
| Notebook with original execution outputs and revised acknowledgment text | [Jaida_NLP_Final_Ablations.ipynb](Jaida_NLP_Final_Ablations.ipynb) |
| Experiment outputs and documented source-text revision | [experiment/](experiment/) |
| Derived descriptive analyses and script | [analysis/](analysis/) |
| Saved-output audit and script | [verification/](verification/) |

## Design and results

Every condition starts from the same pinned released DeHateBERT checkpoint.
Training uses 15,344 examples; 1,921 validation examples select the checkpoint
with highest macro-F1. The 1,923-example source test and 3,728 HateCheck cases are
evaluation sets. The selected epochs are 2 for full control, 1 for frozen encoder,
and 1 for weighted training. The released model has no training epoch.

The shared recipe uses seed 42, two epochs, learning rate 2e-5, batch 8 with
gradient accumulation 2, maximum length 128, and threshold 0.5. Frozen training
updates only 1,538 classifier parameters; encoder dropout remains active. The
weighted variant updates the full model using weights computed only from training
labels. Exact settings and software versions are in each run's configuration.

| Condition | Source-test macro-F1 | HateCheck macro-F1 | HateCheck FPR / FNR |
|---|---:|---:|---:|
| Released | 0.5482 | 0.4176 | 13.73% / 77.37% |
| Full control | 0.8110 | 0.3015 | 5.24% / 92.98% |
| Frozen encoder | 0.6714 | 0.3029 | 5.15% / 92.86% |
| Class weighted | 0.8136 | 0.3187 | 6.35% / 90.95% |

Full training improves source-test performance but weakens functional performance
on HateCheck. Lower false-positive rates accompany higher miss rates. Results are
exploratory, use one seed, and do not establish bias mitigation or population
performance. The source test is held out from added training; independence from
the released model's upstream training is not established.

## Audit saved outputs without training

Run from the repository root with Python 3. The audit uses only the standard
library and does not execute the notebook or train a model:

```bash
python final/verification/audit_saved_results.py \
  --results-root final/experiment \
  --notebook final/Jaida_NLP_Final_Ablations.ipynb \
  --output-dir final/verification/recomputed
```

The revised audit passed all **567 checks**: 79 original export files retain their
original byte identities, and five source or packaging files have exact documented
editorial mappings. It checks artifact hashes, split identities, checkpoint selection, notebook/source
consistency, and metrics recomputed from predictions, including all 12 overall
evaluations and 116 functionality rows. It automatically reads
[editorial_revision.json](verification/editorial_revision.json) beside the audit
script. That map records the exact original and revised hashes for five source or
packaging files edited after execution; all other experiment files retain strict
original-hash checks. The notebook's saved outputs are checked against their
recorded original-output digest. These checks establish saved-output and editorial
revision consistency, not independent retraining or execution of the revised text.

## Recreate the descriptive analyses

This requires NumPy and pandas. The output directory is outside the preserved
experiment evidence directory:

```bash
python -m pip install numpy pandas
python final/analysis/derive_final_analysis.py \
  --results-root final/experiment \
  --output-dir final/analysis/recomputed
```

The script recreates overall and functionality metrics, paired error transitions,
class-specific score changes, and matched identity FPRs. It adds no training runs
or significance tests. All five recreated CSVs matched the initial analyses'
parsed numerical values exactly.

## Preserved history and optional fresh training

`experiment/experiment_plan.json` and the original status prose in
`experiment/SOURCE_MANIFEST.json` predate execution. Completion is recorded in
`experiment/runs/*/status.json` and
[final_run_status.csv](experiment/results/final_run_status.csv).

Acknowledgment text was edited after execution in the source documentation,
stored source descriptions, and notebook helper bundle. `SOURCE_MANIFEST.json`
now lists the current bundle's file checksums and explains that documentation
revision. The original `EXPORT_MANIFEST.json` and every run's source contracts,
artifact hashes, predictions, metrics, and training logs remain unchanged.
The editorial map bridges the five revised files to their original recorded
identities. The notebook retains its original execution outputs; the revised
acknowledgment text does not represent a new experiment. Keep new analyses outside
`experiment/`, whose original file inventory is still checked exactly.

The small export omits raw dataset text and trained weights. To perform fresh
training, open the notebook in a new Colab GPU runtime and run its numbered cells
in order. It downloads pinned public sources and recreates the experiment folder.
Record the new outputs separately; numerical identity is not guaranteed across
GPU operations and software environments. Historical Update 1/2 measurements are
retained under `experiment/reference/` and in the repository's earlier folders;
the current ablations compare against the current full control.
