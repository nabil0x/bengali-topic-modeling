# Language-Aware Topic Modeling for Bengali Mental Health Corpora

This repository contains the analysis code and manuscript for the paper **"Language-Aware Topic Modeling for Non-Latin Low-Resource Mental Health Corpora"**, which introduces the **Bengali-Aware Preprocessing Continuum (BAPC)** — a diagnostic framework for evaluating preprocessing and model compatibility in low-resource topic modeling.

## Paper

The manuscript (`manuscript/paper1_topic_modeling_v4.tex`) presents:

- **BAPC Framework**: A systematic preprocessing ablation across 7 strategies showing that minimal preprocessing outperforms aggressive cleaning by 21.5% for Bengali text
- **Cross-Paradigm Comparison**: LDA, NMF, BERTopic, and Top2Vec evaluated on coherence, stability, network structure, and human judgment
- **Tool-Level Diagnostics**: Documentation of systematic failures in English-centric NLP tools when applied to Bengali (Top2Vec, BERTopic defaults, scikit-learn TF-IDF)
- **Multi-Layer Evaluation**: Automated metrics, seed stability (20 initializations), topic-network analysis, computational expert evaluation, and three-annotator human validation
- **Practical Guidelines**: Actionable recommendations for topic modeling in morphologically rich, low-resource languages

## Repository Structure

```
.
├── manuscript/
│   ├── paper1_topic_modeling_v4.tex    # LaTeX source
│   └── paper1_topic_modeling_v4.pdf    # Compiled PDF
├── analysis_v4/
│   ├── config.py                       # Configuration and preprocessing parameters
│   ├── data_loader.py                  # Data loading utilities
│   ├── model_comparison.py             # Model training and comparison
│   ├── preprocessing_ablation.py       # BAPC preprocessing ablation
│   ├── stability.py                    # Seed stability analysis
│   ├── expert_evaluation.py            # Computational expert evaluation
│   ├── topic_network.py                # Topic network analysis
│   ├── statistical_comparison.py       # Statistical tests (bootstrap, Wilcoxon)
│   ├── review_enhancements.py          # Additional analysis for review
│   └── run_all.py                      # Main analysis pipeline
├── requirements.txt                    # Python dependencies
└── README.md
```

## Reproduction

### Prerequisites

- Python 3.10+
- XeLaTeX (for compiling the manuscript with Bengali Unicode)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Analysis

```bash
cd analysis_v4
python run_all.py
```

This reproduces all results reported in the paper:
- Preprocessing ablation (7 strategies × 4 models)
- Model comparison (LDA, NMF, BERTopic, Top2Vec)
- Seed stability (20 random initializations)
- Topic network analysis
- Expert evaluation (3 judge profiles × 5 dimensions)

### Compile Manuscript

```bash
cd manuscript
xelatex paper1_topic_modeling_v4.tex
xelatex paper1_topic_modeling_v4.tex  # Second pass for cross-references
```

## Key Findings

| Finding | Value |
|---------|-------|
| Best preprocessing | No stopwords, no stemming (BAPC S6/S7) |
| Coherence improvement over aggressive cleaning | 21.5% |
| Most stable model | NMF (Jaccard = 0.715) |
| Least stable model | LDA (Jaccard = 0.223) |
| Failed model | Top2Vec (non-ASCII corruption) |

## Citation

If you use this code or framework, please cite:

```bibtex
@article{nabil2026bengali,
  title={Language-Aware Topic Modeling for Non-Latin Low-Resource Mental Health Corpora},
  author={Nabil, Ann Naser},
  year={2026}
}
```

## License

This code is provided for research reproducibility. Please check the license for specific terms.

## Contact

For questions about the code or analysis:
- **Ann Naser Nabil**: [ann.n.nabil@gmail.com](mailto:ann.n.nabil@gmail.com)
- **ORCID**: [0009-0006-3561-045X](https://orcid.org/0009-0006-3561-045X)

## Data Availability

The Bengali mental health corpus (Moner Janala) is available from the corresponding author upon reasonable request, subject to Prothom Alo's terms of use.
