# Publish Papers

This repository contains the IMM-KalmanNet manuscript and its experimental sources.

The 2026-12-10 revision preserves neural learning of internal IMM quantities, with causal windows, probability-marginal constraints and consistent effective innovation moments. It adds calibrated/adaptive references, controlled ablations and independent holdouts. **The full learned-moment variant does not uniformly outperform calibrated IMM; this is a research revision, not a submission-ready performance claim.**

- English manuscript: `IMM-KalmanNet/manuscript_springer/main.tex`
- Chinese manuscript: `IMM-KalmanNet/manuscript_zh/main_zh.tex`
- Revision status and frozen protocol: `IMM-KalmanNet/revision/`
- Current experiment instructions: `IMM-KalmanNet/experiments/REPRODUCE_REVISION.txt`
- Verified checkpoints, processed inputs and per-run records: `IMM-KalmanNet/experiments/artifacts/revision_20261210/`
- Current tables and figures: `IMM-KalmanNet/experiments/reports/final_revision_20261210/`

Compile English with `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`; compile Chinese with `latexmk -xelatex -interaction=nonstopmode -halt-on-error main_zh.tex` in the corresponding directory. The original Springer and Chinese drafts remain available in Git history and the external backup.

Older scripts and weights are retained for traceability. Their historical outputs must not be mixed with the current causal evaluation. See the experiment instructions before running them.
