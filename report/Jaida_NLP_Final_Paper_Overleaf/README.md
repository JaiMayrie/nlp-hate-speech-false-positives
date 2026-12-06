# Editable final paper

Author: Jaida Calvin, Purdue University Fort Wayne.
Course: Natural Language Processing, Fall 2026.

## Open in Overleaf

Create a new project using **Upload Project**, select this ZIP, and open `main.tex`. Use the default pdfLaTeX compiler. The included `acl.sty` and `acl_natbib.bst` are the unmodified official ACL style files. The `preprint` option shows the author and page numbers. No changes to margins, body font size, or line spacing were made.

This source was compiled and visually checked. The final document uses five pages in total, including references. The course allows up to five pages of paper content, excluding references.

## Source files

- `main.tex`: complete paper.
- `references.bib`: six references checked against primary sources on December 6, 2026.
- `acl.sty`, `acl_natbib.bst`: official ACL formatting and bibliography style.
- `figures/hatecheck_tradeoff.pdf`: vector chart generated from measured results.
- `make_figure.py`: chart source, requiring pandas and matplotlib.
- `source_provenance.json`: style-file source URLs, Git blob identifiers, and final source hashes.

To reproduce the chart, run the following against an extracted final experiment archive:

```bash
python make_figure.py --results-root /path/to/final/experiment
```

The chart is already included, so running Python is unnecessary for ordinary Overleaf editing.

## What changed after the professor's feedback

1. Introduction: explicit overall contributions.
2. Related work: concrete distinctions from functional testing, training-resource, cross-dataset, and bias research.
3. Methodology: formal binary classification problem, fixed decision rule, and weighted-loss objective.
4. Experimental setup: distinct training, validation, reserved source-test, and HateCheck roles; validation checkpoint-selection table.
5. Results and analysis: all four final conditions; two training ablations; paired and contextual findings; historical results kept separate.

Before submitting, review the paper and upload the companion final GitHub package to the existing project repository. The GitHub upload is a separate step; creating this document does not publish the files. The paper includes the existing repository URL.

The current results are single-seed exploratory measurements. The paper deliberately reports weak HateCheck recall and does not claim bias elimination, a completed second model, or statistically significant gains.
