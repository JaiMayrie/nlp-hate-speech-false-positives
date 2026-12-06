# Evaluating False Positives in AI Hate-Speech Detection

**Identity Mentions and Context**  
Jaida Calvin · Purdue University Fort Wayne · Natural Language Processing, Fall 2026

This project studies whether additional hate-speech training reduces false alarms
without losing the ability to detect hateful text. It evaluates the pinned
`Hate-speech-CNERG/dehatebert-mono-english` model using HateXplain for additional
training and HateCheck for functional diagnostics.

## Final status

The December 6, 2026 Colab run completed all four conditions: the released model,
a repeated full-training control, a frozen-encoder variant, and a class-weighted
variant. The last two are controlled training ablations. Validation macro-F1
selected the checkpoint; all reported decisions use threshold 0.5.

Start with the [final paper](final/report/Jaida_Calvin_NLP_Final_Paper.pdf) and
[final experiment guide](final/README.md). The
[executed notebook](final/Jaida_NLP_Final_Ablations.ipynb),
[saved measurements](final/experiment/results/final_comparison.csv),
[verification report](final/verification/final_results_audit.json), and
[editable Overleaf source](final/report/Jaida_NLP_Final_Paper_Overleaf.zip)
provide the supporting artifacts.

## Main finding

Full training improved source-test macro-F1 but degraded HateCheck performance.
All trained conditions reduced HateCheck false positives while missing more
hateful cases than the released model. Class weighting partly recovered recall
relative to the full control, with additional false positives.

| Condition | HateXplain test macro-F1 | HateCheck macro-F1 | HateCheck FPR | HateCheck FNR |
|---|---:|---:|---:|---:|
| Released | 0.5482 | 0.4176 | 13.73% | 77.37% |
| Full control | 0.8110 | 0.3015 | 5.24% | 92.98% |
| Frozen encoder | 0.6714 | 0.3029 | 5.15% | 92.86% |
| Class weighted | 0.8136 | 0.3187 | 6.35% | 90.95% |

FPR measures false alarms among non-hateful cases; FNR measures missed hateful
cases. Lower FPR alone does not establish overall improvement or bias mitigation.
The [analysis files](final/analysis/) also report paired error changes, matched
identity mentions, and differences across HateCheck contexts.

## Project history

- **Update 1:** [original fine-tuning notebook](Jaida_NLP_Update1_FineTuning.ipynb),
  [code](project.py), [results](results/), [evidence](evidence/), and [tests](tests/).
  These preserve the original October experiment.
- **Update 2:** [analysis and report](update2/), including the original run's
  paired errors, matched identity analysis, and score analysis.
- **Final:** [new experiments and analyses](final/). Primary ablations use the
  newly repeated control in the same runtime; historical scores remain separate.

## Interpretation and reproducibility

This is a single-model, single-seed exploratory study with a shared two-epoch
recipe, not separate optimization for each variant. The source test is held out
from this project's extra training; unknown upstream exposure limits independence
claims. Constructed HateCheck cases do not estimate live-platform error rates.
No second model or repeated-seed results are claimed.

The final export retains code, source revisions, split IDs, predictions, and
logs, but omits raw dataset text and trained weights. The final guide explains
how to audit saved measurements or run a fresh GPU experiment.

AI tools assisted with editing the report, and
checking the analysis. The author executed the experiments in Google Colab.
