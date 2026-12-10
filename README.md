# Publish Papers

Academic manuscripts, journal submission packages, and corresponding experimental source code.

## Repository Structure

Each paper is organized into its own top-level directory:

```text
publish_papers/
└── IMM-KalmanNet/
    ├── manuscript_springer/   # Springer Nature LaTeX submission package (English, 300 DPI figures)
    ├── manuscript_zh/         # Chinese translation LaTeX & PDF
    └── experiments/           # Experimental code, pretrained weights, and plotting scripts
```

## Papers

### 1. IMM-KalmanNet: An RNN-Aided Maneuvering Target Tracking Filter
- **Authors**: Fei Shi, Xuelan Gong (University of Electronic Science and Technology of China)
- **Journal Template**: Springer Nature (`sn-jnl.cls`, `sn-mathphys-num.bst`)
- **Compile English Manuscript**:
  ```bash
  cd IMM-KalmanNet/manuscript_springer
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
- **Compile Chinese Version**:
  ```bash
  cd IMM-KalmanNet/manuscript_zh
  xelatex main_zh.tex && bibtex main_zh && xelatex main_zh.tex && xelatex main_zh.tex
  ```
- **Run CV/CT Simulation Experiments**:
  ```bash
  cd IMM-KalmanNet/experiments
  python run_sim_cvct.py
  ```
