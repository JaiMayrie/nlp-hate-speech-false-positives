# Final experiment status

These tables contain verified completed runs only.
Original Update 1/2 results are separate historical references, not new runs.
Score columns are fractions; delta columns are absolute differences in fractions.
All primary decisions use threshold 0.5. Validation selects checkpoints.
Source-test and HateCheck results do not select configurations or thresholds.
Follow-up studies are exploratory; one seed and uncertain upstream data exposure limit conclusions.

```
      condition    status
       released completed
full_unweighted completed
 frozen_encoder completed
  full_weighted completed
```

## HateCheck
```
      condition  macro_f1  recall_hate      fpr      fnr
       released  0.417592     0.226297 0.137339 0.773703
full_unweighted  0.301511     0.070230 0.052361 0.929770
 frozen_encoder  0.302852     0.071401 0.051502 0.928599
  full_weighted  0.318710     0.090519 0.063519 0.909481
```

Interpret false positives together with missed hate; no improvement is assumed.
