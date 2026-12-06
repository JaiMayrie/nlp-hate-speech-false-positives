# Independent saved-results audit

All 567 consistency checks passed. No neural training or notebook execution was performed.

Checked 84 historical export entries: 79 retain their original hashes and sizes, and 5 have exact documented editorial mappings. Also verified 39 per-run artifact hashes, all 12 overall evaluations, 116 functionality rows, exact error-ID exports, and all 20 current embedded notebook-source files.

## Measured results

| Evaluation | Condition | Epoch | Macro-F1 | Hate recall | FPR | FNR | Accuracy | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| source_test | released | — | 0.548210 | 0.797980 | 0.561324 | 0.202020 | 0.549662 | 746 | 120 |
| source_test | full_unweighted | 2 | 0.810990 | 0.789562 | 0.146727 | 0.210438 | 0.833593 | 195 | 125 |
| source_test | frozen_encoder | 1 | 0.671410 | 0.441077 | 0.119639 | 0.558923 | 0.744670 | 159 | 332 |
| source_test | full_weighted | 1 | 0.813569 | 0.824916 | 0.163281 | 0.175084 | 0.833073 | 217 | 104 |
| hatecheck | released | — | 0.417592 | 0.226297 | 0.137339 | 0.773703 | 0.425161 | 160 | 1983 |
| hatecheck | full_unweighted | 2 | 0.301511 | 0.070230 | 0.052361 | 0.929770 | 0.344421 | 61 | 2383 |
| hatecheck | frozen_encoder | 1 | 0.302852 | 0.071401 | 0.051502 | 0.928599 | 0.345494 | 60 | 2380 |
| hatecheck | full_weighted | 1 | 0.318710 | 0.090519 | 0.063519 | 0.909481 | 0.354882 | 74 | 2331 |
| validation | released | — | 0.536834 | 0.799325 | 0.579066 | 0.200675 | 0.537741 | 769 | 119 |
| validation | full_unweighted | 2 | 0.831239 | 0.797639 | 0.121988 | 0.202361 | 0.853201 | 162 | 120 |
| validation | frozen_encoder | 1 | 0.694806 | 0.482293 | 0.115964 | 0.517707 | 0.760021 | 154 | 307 |
| validation | full_weighted | 1 | 0.818058 | 0.807757 | 0.146837 | 0.192243 | 0.839146 | 195 | 114 |

Rates are fractions; multiply by 100 for percent.

## Main interpretation

The full control improves source-test macro-F1 from 0.548210 to 0.810990 while reducing source-test FPR from 56.13% to 14.67%. On HateCheck it reduces FPR from 13.73% to 5.24%, but hate recall falls from 22.63% to 7.02%. Thus source-domain gains do not imply better functional generalization.

Class weighting modestly changes the tradeoff relative to the full control: source-test recall rises by 3.54 percentage points and FPR rises by 1.66 points; HateCheck recall rises by 2.03 points and FPR rises by 1.12 points. Weighted HateCheck recall remains only 9.05%, below the released checkpoint's 22.63%.

Classifier-only training yields nearly the same HateCheck errors as the full control (60 versus 61 FP, 2380 versus 2383 FN), but much weaker source-test macro-F1 (0.671410 versus 0.810990). These single-seed differences do not establish equivalence or statistical significance.

## Selection and parameter checks

- Full control: epoch 2 selected; validation macro-F1 0.8312388317478673.
- Frozen encoder: epoch 1 selected; validation macro-F1 0.6948058325869311.
- Class weighted: epoch 1 selected; validation macro-F1 0.8180584056827152.
- Frozen encoder records 1,538 trainable classifier parameters; the full variants record all 167,357,954 parameters trainable. Saved frozen encoder hashes are identical before/after; all trained classifier hashes change.
- Class weights independently recompute to 0.723705310819734 for non-hate and 1.617541640312039 for hate; recorded float32 values agree.

## Limits and documentation notes

- Source acknowledgment text, stored source descriptions, packaging checksums, and the notebook embedded bundle were revised after execution. Historical export and run-contract hashes remain unchanged. The explicit editorial map links those historical identities to current bytes; numerical evidence and retained notebook outputs are checked without rerunning experiments.
- Module-body hashes match the pre-edit semantic hashes recorded during the editorial revision, with only first module docstrings excluded. This is a documentation-revision consistency check, not a claim that the edited bytes were the original executed source. The map records original notebook and bundle digests; their original bytes are not included here for a separate rehash.
- The archive preserves predictions and code, not trained weights or raw dataset text. Parameter-state assertions can be checked for internal consistency, not rehashed from omitted weights.
- The static source manifest and experiment plan retain their original pre-execution status prose. Actual run statuses, histories, and outputs all establish completion; preserve the original hashes and explain the metadata scope rather than altering these evidence files.
- Single seed 42; the notebook records a nondeterministic attention warning. No across-seed uncertainty or statistical superiority claim is justified.
- The two full-training runs each skipped two AMP optimizer updates in epoch 1. Successful update counts are 1916 for full variants and 1918 for frozen. The nominal recipe is shared but exact update counts differ as recorded.
- HateCheck-informed follow-ups are exploratory. Validation selected checkpoints; source-test and HateCheck scores did not select epochs or thresholds.
- The source test was held out from this project's additional training, but unknown upstream exposure prevents a guaranteed unseen-data claim.
- The common fixed recipe is not a separately optimized hyperparameter search for classifier-only or weighted variants.
- Earlier Update 1 numbers are historical and differ slightly from the new control; use new control in ablation comparisons.
